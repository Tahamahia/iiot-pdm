"""E8 / A4: E5 (CWRU fan end, SKF 6203, unseen bearings) re-run with the remedy set chosen in A3.

Data exactly as E5 (scripts/e5_unseen_bearing.fe_split): FE accelerometer, loads 1-3; healthy
calibration = first 60 % of each healthy record, healthy evaluation = last 40 %, every FE fault
record evaluated. Nothing is tuned on these data; the remedy set and its settings come from A3.

Decision lengths:
  * 2048 samples (0.17 s), E5's own windows (220 per record, evenly spaced, as E5);
  * 1 s and 4 s segments, non-overlapping in the evaluation part, step 0.25 s in the calibration
    part (as E7's calibration windows overlap).
The rule is the DAES comb rule with the chosen remedies (pdm.dsp.remedies), calibrated on the
healthy calibration segments (99th percentile of the max z). Adaptations forced by the data,
fixed before the run:
  * CWRU has no speed channel: the nominal rpm of the record is used (TSA with constant speed).
  * R2 (lines fixed in Hz) needs a census at two clearly different speeds; CWRU loads differ by
    2 % in speed, so R2 is not applicable and is dropped if chosen.
  * R6: the band is re-chosen on the CWRU FE healthy calibration segments (same kurtogram, minimum
    width 2 x 25 orders at 1797 rpm, no inverter: the CWRU motor is line-fed).
  * R4: interferers = integer orders 1..30 and multiples of the 60 Hz supply.
  * R5: one calibration per motor load (1, 2, 3 hp).
Metric: E5's 4-class balanced accuracy (ball recall included), and recall per class. Reference:
E5 physics_rule (results/repro_torch/e5.jsonl, 46.9 %) and the plain DAES comb rule (no remedy)
on the same segments.

Usage:  python scripts/e8_e5_recheck.py [--data data/cwru] [--out results/phase3]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e8_remedies import n_remedies, name, rule_fit, rule_predict   # noqa: E402

from pdm.bearing import SKF_6203                     # noqa: E402
from pdm.datasets.cwru import load_record            # noqa: E402
from pdm.datasets.protocols import CLASSES_4          # noqa: E402
from pdm.diagnosability import Interferers, assess   # noqa: E402
from pdm.dsp import remedies as R                    # noqa: E402
from pdm.dsp.daes import DEFECTS                     # noqa: E402
from pdm.dsp.envelope import spectral_kurtosis       # noqa: E402

FS = 12_000
IDX = {c: i for i, c in enumerate(CLASSES_4)}
ORDERS = SKF_6203.fault_orders()


def records(root):
    """(load, label, rpm, part, signal): healthy split 60/40 as E5, faults whole."""
    out = []
    for load in (1, 2, 3):
        rec = load_record(Path(root, "Normal", f"Normal_{load}.mat"), channel="FE", target_fs=FS)
        cut = int(0.6 * len(rec.signal))
        out.append((load, 0, rec.rpm, "cal", rec.signal[:cut]))
        out.append((load, 0, rec.rpm, "eval", rec.signal[cut:]))
        for p in sorted(Path(root, "12k_FE").glob(f"*_{load}.mat")):
            r = load_record(p, channel="FE")
            out.append((load, IDX[r.fault], r.rpm, "eval", r.signal))
    return out


def segments(x, L, part, e5_windows):
    if e5_windows:
        return [x[s:s + L] for s in np.linspace(0, len(x) - L, 220).astype(int)]
    step = L // 4 if part == "cal" else L
    return [x[s:s + L] for s in range(0, len(x) - L + 1, step)]


def evidence(args):
    x, rpm, key, band, s_max, eps = args
    src, bnd, nt, win = key
    x = np.asarray(x, np.float32)
    T, fr = len(x) / FS, rpm / 60
    if src == "R1b":
        r, M = R.tsa_residual(x.astype(np.float64), FS, np.full(2, rpm, np.float64), FS / (len(x) - 1))
        f, S = R.spectrum(r, M, None if bnd == "full" else (band[0] / fr, band[1] / fr)); frx = 1.0
        lines1, half, medh = np.arange(1, 26, dtype=float), 2 / (T * fr), 10 / fr
    else:
        f, S = R.spectrum(x, FS, None if bnd == "full" else band); frx = fr
        lines1, half, medh = np.arange(1, 26) * fr, 2 / T, 10.0
    top = np.searchsorted(f, 25.5 * frx)
    f, S = f[:top], S[:top]
    if nt in ("R1", "R1+R2"):
        S = R.notch(f, S, lines1, half, medh)
    L = R.log_level(f, S, frx)
    if win == "R3":
        return R.tooth_evidence(f, L, frx, ORDERS, s_max, eps, T)
    return R.cells_evidence(f, L, frx, ORDERS)


def sk_band(xs):
    best, n = None, 4
    while FS / n >= 2 * 25 * 1797 / 60:
        sk = np.mean([spectral_kurtosis(np.asarray(x, np.float64), FS, n)[1] for x in xs], 0)
        f = spectral_kurtosis(np.asarray(xs[0], np.float64), FS, n)[0]
        df = FS / n
        for fc, v in zip(f, sk):
            lo, hi = fc - df / 2, fc + df / 2
            if lo >= 500 and hi <= 0.9 * FS / 2 and (best is None or v > best[2]):
                best = (lo, hi, float(v), n)
        n *= 2
    return best


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cwru")
    ap.add_argument("--out", default="results/phase3")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    t0 = time.time()
    rem = [json.loads(l) for l in open(out / "e8_remedies.jsonl", encoding="utf-8")]
    setup = rem[0]
    chosen = next(r for r in rem if r["kind"] == "variant" and r["variant"] == setup["chosen"])
    key = list(chosen["key"])
    dropped = []
    if "R2" in key[2]:
        key[2] = "R1" if key[2] == "R1+R2" else "none"; dropped.append("R2")
    s_max, eps = setup["slip"]["s_max"], setup["slip"]["eps"]
    e5 = next(json.loads(l) for l in open("results/repro_torch/e5.jsonl") if '"physics_rule"' in l)
    recs = records(a.data)
    rows = []
    variants = {"plain DAES comb rule": ("raw", "full", "none", "cells", "off", "pooled"),
                f"chosen: {name(tuple(key))}": tuple(key)}
    for L, e5w, label in [(2048, True, "E5 windows, 2048 samples (0.17 s)"), (FS, False, "1-s segments"),
                          (4 * FS, False, "4-s segments")]:
        segs = [(ld, y, rpm, part, s) for ld, y, rpm, part, x in recs for s in segments(x, L, part, e5w)]
        band = sk_band([s for ld, y, rpm, part, s in segs if part == "cal"][::5])
        meta = {"y": np.array([s[1] for s in segs]), "load": np.array([s[0] for s in segs]),
                "is_cal": np.array([s[3] == "cal" for s in segs])}
        gates = {}
        for ld in (1, 2, 3):
            rpm = float(np.mean([s[2] for s in segs if s[0] == ld]))
            rr = assess(SKF_6203, rpm, T=L / FS, s_max=s_max, eps=eps, interferers=Interferers(fe_hz=60.0))
            gates[ld] = np.array([[r["separable"] for r in rr if r["channel"] == d] for d in DEFECTS])
        for vname, v in variants.items():
            with ProcessPoolExecutor(a.jobs) as ex:
                E = np.stack(list(ex.map(evidence, [(s[4], s[2], v[:4], band[:2], s_max, eps) for s in segs],
                                         chunksize=64)))
            G = np.stack([gates[ld] if v[4] == "R4" else np.ones((3, 3), bool) for ld in meta["load"]])
            with np.errstate(invalid="ignore"):
                ch = np.where(G.any(2), (E * G).sum(2) / G.sum(2), np.nan)
            pred = np.zeros(len(segs), int)
            for g in ((1, 2, 3) if v[5] == "R5" else (None,)):
                sc = meta["is_cal"] & ((meta["load"] == g) if g else True)
                se = ~meta["is_cal"] & ((meta["load"] == g) if g else True)
                if np.all(np.isnan(ch[sc])):
                    pred[se] = 0                               # every channel gated: no decision possible
                    continue
                mu, sd, t = rule_fit(ch[sc])
                pred[se] = rule_predict(ch[se], mu, sd, t)
            y = meta["y"][~meta["is_cal"]]; p = pred[~meta["is_cal"]]
            recall = [float(np.mean(p[y == c] == c)) for c in range(4)]
            row = {"segments": label, "segment_samples": L, "variant": vname, "key": list(v),
                   "balanced_acc_4": float(np.mean(recall)), "recall": recall,
                   "n_eval_per_class": np.bincount(y, minlength=4).tolist(),
                   "n_calibration": int(meta["is_cal"].sum()), "R6_band_cwru": band,
                   "gates": {str(k): g.tolist() for k, g in gates.items()},
                   "all_channels_gated": bool(v[4] == "R4" and not any(g.any() for g in gates.values()))}
            rows.append(row); print(json.dumps(row), flush=True)
    with open(out / "e8_e5_recheck.jsonl", "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"kind": "setup", "chosen_in_A3": setup["chosen"], "applied": name(tuple(key)),
                             "dropped": dropped, "e5_physics_rule": e5, "runtime_s": time.time() - t0}) + "\n")
        for r in rows:
            fh.write(json.dumps({"kind": "result", **r}) + "\n")
    M = ["# E8 / A4: E5 (CWRU fan end, SKF 6203) re-run with the A3 remedy set", "",
         "Generated by `scripts/e8_e5_recheck.py` from `e8_e5_recheck.jsonl`. Metric: E5's 4-class balanced "
         "accuracy (chance 25 %).", "",
         f"Remedy set chosen in A3: **{setup['chosen']}**; applied here: **{name(tuple(key))}**"
         + (f" (dropped: {', '.join(dropped)}, not applicable on CWRU)" if dropped else "") + ".", "",
         "| Decision length | Rule | balanced acc. 4-class (%) | balanced acc. N / IR / OR only (%) | recall N / IR / OR / B (%) | eval segments N / IR / OR / B | calibration segments |",
         "|---|---|---|---|---|---|---|",
         f"| 2048 samples (E5) | E5 physics_rule (reference, `results/repro_torch/e5.jsonl`) | {100 * e5['balanced_acc']:.1f} | {100 * np.mean(e5['recall'][:3]):.1f} | "
         + " / ".join(f"{100 * x:.1f}" for x in e5["recall"]) + f" | {' / '.join(map(str, e5['class_counts']))} | 660 |"]
    for r in rows:
        M.append(f"| {r['segments']} | {r['variant']}{' (all channels gated)' if r['all_channels_gated'] else ''} | "
                 f"{100 * r['balanced_acc_4']:.1f} | {100 * np.mean(r['recall'][:3]):.1f} | " + " / ".join(f"{100 * x:.1f}" for x in r["recall"]) +
                 f" | {' / '.join(map(str, r['n_eval_per_class']))} | {r['n_calibration']} |")
    M += ["", "The N / IR / OR column leaves out the ball class, which R4 gates on the 6203 (2BSF is within 0.31 % "
          "of 4 x shaft speed). At 0.17 s no tooth of any channel is separable (one bin = 0.2 orders), so R4 leaves "
          "no channel and every segment is called healthy."]
    (out / "e8_e5_recheck.md").write_text("\n".join(M) + "\n", encoding="utf-8")
    print("\n".join(M))


if __name__ == "__main__":
    main()
