"""E8 / A3 (Paderborn dev split only): remedies for the interference found in A2, alone and combined.

Scoring is E7's DAES-rule scoring (scripts/e7_paderborn_dev.py): the same calibration measurements
(healthy K001-K003, measurement numbers 1-12, all 4 conditions: 144 records) and evaluation
measurements (healthy 13-20, every faulty measurement: 96 / 400 / 480 records), 3-class balanced
accuracy (a "ball" decision counts as wrong), recall per class, per condition, accuracy per bearing.
One decision per whole record (about 4 s). References: E7's DAES rule at 1.0 s (from
results/phase3/e7_dev.jsonl) and the same rule on the whole record (no remedy).

Remedies (pdm.dsp.remedies):
  R1   synchronous notch: SES bins within +/-2 Delta f of k f_r (k = 1..25, measured mean speed)
       replaced by the median over +/-10 Hz.
  R1b  TSA residual: angular resampling with the measured speed channel, minus the synchronous
       average, then the DAES pipeline in the order domain.
  R2   notch (as R1) of the lines that A2 shows to be fixed in Hz. To keep the evaluation
       measurements out of the choice, the census is recomputed here from the calibration
       records only (healthy measurements 1-12; same rules as scripts/e8_peak_census.py).
  R3   slip-aware asymmetric tooth intervals (pdm.diagnosability.tooth_interval) instead of the
       DAES comb cells. s_max and eps are the 5th / 95th percentiles of the relative offset of the
       measured defect peak from theory in the CWRU drive-end Phase 1 records that Phase 1
       diagnosed correctly (results/phase1/records.csv, CPW method); slip lowers the defect
       frequency, so s_max = -P5, eps = P95.
  R4   gating: a tooth (channel d, harmonic h) that is not separable from an interferer
       (pdm.diagnosability.assess: integer orders 1..30, the R2 fixed lines, multiples of f_e,
       T = 4 s, condition mean speed) is left out of the channel's mean; a channel with no
       separable tooth is left out entirely ("not diagnosable by envelope analysis on this
       machine").
  R5   calibration per operating condition (36 healthy records each) instead of pooled (144).
       np.percentile interpolates linearly: with n = 36 the 99th percentile sits at rank
       0.99 * 35 = 34.65, i.e. 65 % of the way from the second-largest to the largest calibration
       max-z. With n = 144 it is at rank 141.57.
  R6   band: spectral kurtosis averaged over the healthy calibration records, coarse kurtogram as
       pdm.dsp.envelope.select_band (window lengths 4..32, band widths fs/n >= 1250 Hz = 2 x 25
       orders at 1500 rpm, 500 Hz .. 0.9 fs/2), excluding bands within 2 kHz of the inverter
       switching frequency measured in A2 (15 987 Hz) and its multiples. The band is applied as a
       mask on the pre-whitened spectrum (pdm.dsp.remedies.spectrum). Note: the band is chosen on
       healthy data, so it is the most impulsive band of the healthy machine.

All 2 x 2 x 4 x 2 x 2 x 2 = 128 combinations of {raw, R1b} x {full band, R6} x {no notch, R1, R2,
R1+R2} x {comb cells, R3} x {no gating, R4} x {pooled, R5} are scored. Selection rule (fixed
before the run): the variant with the fewest remedies among those within 1 pp of the best
balanced accuracy (ties: higher accuracy); per-bearing results play no part.

Usage:  python scripts/e8_remedies.py [--data data/paderborn] [--out results/phase3] [--jobs 8]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e7_paderborn_dev import N_CAL, scores           # noqa: E402  (E7's metric, unchanged)
from e8_peak_census import group_peaks              # noqa: E402

from pdm.bearing import PADERBORN_6203               # noqa: E402
from pdm.daes_rule import comb                       # noqa: E402
from pdm.datasets import paderborn as P              # noqa: E402
from pdm.diagnosability import Interferers, assess   # noqa: E402
from pdm.dsp import remedies as R                    # noqa: E402
from pdm.dsp.daes import DEFECTS, daes               # noqa: E402
from pdm.dsp.envelope import spectral_kurtosis       # noqa: E402

FS = 64_000
SWITCH_HZ = 15_987.0          # A2, phase-current PSD
MIN_BW = 1250.0
ORDERS = PADERBORN_6203.fault_orders()
SOURCES, BANDS, NOTCHES, WINDOWS = ("raw", "R1b"), ("full", "R6"), ("none", "R1", "R2", "R1+R2"), ("cells", "R3")


def slip_from_phase1(path="results/phase1/records.csv"):
    import csv
    off = []
    for r in csv.DictReader(open(path)):
        k = r["fault"]
        if k != "Normal" and r["pred_cpw"] == k:
            off.append(100 * (float(r[f"fmeas_cpw_{k}"]) - float(r[f"ftheo_{k}"])) / float(r[f"ftheo_{k}"]))
    off = np.array(off)
    p5, p50, p95 = np.percentile(off, [5, 50, 95])
    return {"n": len(off), "min_pct": off.min(), "p5_pct": p5, "median_pct": p50, "p95_pct": p95,
            "max_pct": off.max(), "s_max": max(-p5, 0) / 100, "eps": max(p95, 0) / 100}


def fixed_lines_from_calibration(census="results/phase3/e8_peak_census.jsonl"):
    """Lines fixed in Hz (present within Delta f at 1500 and at 900 rpm), from the calibration records."""
    recs = [json.loads(l) for l in open(census, encoding="utf-8")]
    recs = [r for r in recs if r["kind"] == "record" and r["index"] <= N_CAL]
    dF = 1 / np.median([r["T_s"] for r in recs])
    conds = sorted({r["condition"] for r in recs})
    G = {c: [g["hz"] for g in group_peaks([r for r in recs if r["condition"] == c], 2 * 64000 / 2 ** 18)] for c in conds}
    slow = [c for c in conds if c.startswith("N09")]
    fast = [c for c in conds if c.startswith("N15")]
    fixed = set()
    for c in conds:
        other = [h for oc in (fast if c in slow else slow) for h in G[oc]]
        fixed |= {round(f, 2) for f in G[c] if any(abs(f - h) <= dF for h in other)}
    lines = []
    for f in sorted(fixed):                        # merge duplicates within Delta f
        if not lines or f - lines[-1] > dF:
            lines.append(f)
    return lines, len(recs)


def sk_band(cal):
    """Band of the largest mean spectral kurtosis over the calibration records (see module doc)."""
    best, table = None, []
    n = 4
    while FS / n >= MIN_BW:
        sk = None
        for m in cal:
            f, s = spectral_kurtosis(m.x.astype(np.float64), FS, n)
            sk = s if sk is None else sk + s
        sk /= len(cal)
        df = FS / n
        for fc, v in zip(f, sk):
            lo, hi = fc - df / 2, fc + df / 2
            ok = lo >= 500 and hi <= 0.9 * FS / 2 and not any(lo < k * SWITCH_HZ + 2000 and hi > k * SWITCH_HZ - 2000
                                                                for k in (1, 2))
            table.append({"nperseg": n, "f_lo": lo, "f_hi": hi, "mean_sk": float(v), "admissible": bool(ok)})
            if ok and (best is None or v > best["mean_sk"]):
                best = table[-1]
        n *= 2
    return best, table


def record_evidence(args):
    """Evidence arrays (3 channels x 3 harmonics) of one record for every source/band/notch/window."""
    x, rpm, speed, speed_fs, band, fixed, s_max, eps = args
    T = len(x) / FS              # x stays float32 on the raw path, exactly as E7 fed daes()
    fr = rpm / 60.0
    out, extra = {}, {}
    r, M = R.tsa_residual(x.astype(np.float64), FS, speed, speed_fs)
    for src in SOURCES:
        for bnd in BANDS:
            if src == "raw":
                f, S = R.spectrum(x, FS, band if bnd == "R6" else None); frx = fr
                lines1, lines2 = np.arange(1, 26) * fr, np.array(fixed)
                half, medh = 2 / T, 10.0
            else:
                b = None if bnd == "full" else (band[0] / fr, band[1] / fr)
                f, S = R.spectrum(r, M, b); frx = 1.0
                lines1, lines2 = np.arange(1, 26, dtype=float), np.array(fixed) / fr
                half, medh = 2 / (T * fr), 10.0 / fr
            top = np.searchsorted(f, 25.5 * frx)
            f, S = f[:top], S[:top]
            for nt in NOTCHES:
                Sn = S
                if nt in ("R1", "R1+R2"):
                    Sn = R.notch(f, Sn, lines1, half, medh)
                if nt in ("R2", "R1+R2"):
                    Sn = R.notch(f, Sn, lines2, half, medh)
                L = R.log_level(f, Sn, frx)
                out[(src, bnd, nt, "cells")] = R.cells_evidence(f, L, frx, ORDERS)
                # R3 tooth width D = 1/(T f_r) orders. On the R1b path the axis is already in orders
                # (frx = 1), so the record length must be given in revolutions, T f_r (E10 / 1.4 fix: it
                # was given in seconds, which made D 1/f_r times too wide on the R1b path only).
                out[(src, bnd, nt, "R3")] = R.tooth_evidence(f, L, frx, ORDERS, s_max, eps, T if src == "raw" else T * fr)
                if src == "raw" and bnd == "full" and nt == "none":
                    extra = {f"{d}_h{h}_offset_pct": R.peak_offset(f, L, frx, h * ORDERS[d])
                             for d in ("BPFO", "BPFI") for h in (1, 2, 3)}
    return out, extra


def rule_fit(E, percentile=99.0):
    """CombRule (pdm.daes_rule) on channel evidence that may contain NaN (gated channels)."""
    mu, sd = np.nanmean(E, 0), np.nanstd(E, 0) + 1e-6
    z = (E - mu) / sd
    return mu, sd, float(np.percentile(np.nanmax(z, 1), percentile))


def rule_predict(E, mu, sd, thr):
    z = (E - mu) / sd
    zz = np.where(np.isnan(z), -np.inf, z)
    return np.where(zz.max(1) > thr, 1 + zz.argmax(1), 0)


def evaluate(meta, EV, gates, variant):
    src, bnd, nt, win, gate, cal = variant
    E = np.stack([e[(src, bnd, nt, win)] for e in EV])                 # (n, 3, 3)
    G = np.stack([gates[c] if gate == "R4" else np.ones((3, 3), bool) for c in meta["cond"]])
    with np.errstate(invalid="ignore"):
        ch = np.where(G.any(2), (E * G).sum(2) / G.sum(2), np.nan)      # (n, 3)
    is_cal, cond = meta["is_cal"], meta["cond"]
    pred = np.zeros(len(E), int)
    thr = {}
    groups = sorted(set(cond)) if cal == "R5" else [None]
    for g in groups:
        sel_c = is_cal & ((cond == g) if g else True)
        sel_e = ~is_cal & ((cond == g) if g else True)
        mu, sd, t = rule_fit(ch[sel_c])
        pred[sel_e] = rule_predict(ch[sel_e], mu, sd, t)
        thr[g or "pooled"] = t
    ev = ~is_cal
    return scores(meta["y"][ev], pred[ev], cond[ev], meta["bearing"][ev]), thr


def n_remedies(v):
    src, bnd, nt, win, gate, cal = v
    return (src == "R1b") + (bnd == "R6") + {"none": 0, "R1": 1, "R2": 1, "R1+R2": 2}[nt] + (win == "R3") + \
        (gate == "R4") + (cal == "R5")


def name(v):
    src, bnd, nt, win, gate, cal = v
    parts = [p for p, on in [("R1b", src == "R1b"), ("R6", bnd == "R6"), ("R1", "R1" in nt.split("+")),
                             ("R2", "R2" in nt.split("+")), ("R3", win == "R3"), ("R4", gate == "R4"),
                             ("R5", cal == "R5")] if on]
    return " + ".join(parts) or "none (whole record)"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/paderborn")
    ap.add_argument("--out", default="results/phase3")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    t0 = time.time()
    setup = {}
    setup["slip"] = slip_from_phase1()
    s_max, eps = setup["slip"]["s_max"], setup["slip"]["eps"]
    fixed, n_census = fixed_lines_from_calibration()
    setup["fixed_lines_hz"] = fixed
    setup["fixed_lines_from_n_records"] = n_census
    M = P.load("dev", root=a.data, side=("speed",))                    # never "test"
    assert all(m.fs == FS for m in M), "expected 64 kHz vibration in every measurement (E10 / 1.4)"
    cal = [m for m in M if m.label == 0 and m.index <= N_CAL]
    band, sk_table = sk_band(cal)
    setup["R6_band"] = band
    print(json.dumps(setup), flush=True)
    conds = P.split_config()["conditions"]
    cond_rpm = {c: float(np.mean([m.rpm for m in cal if m.condition == c])) for c in conds}
    gates, sep = {}, {}
    for c in conds:
        fr = cond_rpm[c] / 60
        rows = assess(PADERBORN_6203, cond_rpm[c], T=4.0, s_max=s_max, eps=eps,
                      interferers=Interferers(max_order=30, fixed_hz=tuple(fixed), fe_hz=4 * fr))
        gates[c] = np.array([[r["separable"] for r in rows if r["channel"] == d] for d in DEFECTS])
        sep[c] = [{k: r[k] for k in ("channel", "h", "separable", "nearest", "offset_pct", "offset_bins", "in_tooth")}
                  for r in rows]
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(record_evidence, [(m.x, m.rpm, *m.side["speed"], (band["f_lo"], band["f_hi"]), fixed,
                                             s_max, eps) for m in M], chunksize=2))
    EV = [r[0] for r in res]
    print(f"evidence of {len(M)} records: {time.time() - t0:.0f} s", flush=True)
    meta = {"y": np.array([m.label for m in M]), "cond": np.array([m.condition for m in M]),
            "bearing": np.array([m.bearing for m in M]),
            "is_cal": np.array([m.label == 0 and m.index <= N_CAL for m in M])}
    # exactness: the plain path equals comb(daes(whole record))
    chk = [int(i) for i in np.linspace(0, len(M) - 1, 6)]
    diff = max(float(np.abs(comb(daes(M[i].x, FS, M[i].rpm, PADERBORN_6203))
                            - EV[i][("raw", "full", "none", "cells")].mean(1)).max()) for i in chk)
    setup["exactness_max_abs_diff_vs_daes_comb"] = diff
    ka01 = [r[1] for m, r in zip(M, res) if m.bearing == "KA01"]
    setup["KA01_peak_offsets_pct"] = {k: {"median": float(np.median([e[k] for e in ka01])),
                                          "p5": float(np.percentile([e[k] for e in ka01], 5)),
                                          "p95": float(np.percentile([e[k] for e in ka01], 95))}
                                      for k in ka01[0]}
    variants = list(itertools.product(SOURCES, BANDS, NOTCHES, WINDOWS, ("off", "R4"), ("pooled", "R5")))
    rows = []
    for v in variants:
        sc, thr = evaluate(meta, EV, gates, v)
        rows.append({"variant": name(v), "key": list(v), "n_remedies": n_remedies(v), "thresholds": thr, **sc})
    e7 = [json.loads(l) for l in open(out / "e7_dev.jsonl")]
    e7ref = next(r for r in e7 if r.get("part") == "E7" and r["model"] == "DAES_comb" and abs(r["interval_s"] - 1.0) < 1e-9)
    best = max(r["balanced_acc_3"] for r in rows)
    near = [r for r in rows if r["balanced_acc_3"] >= best - 0.01]
    chosen = min(near, key=lambda r: (r["n_remedies"], -r["balanced_acc_3"]))
    setup.update({"separability": sep, "gates": {c: g.tolist() for c, g in gates.items()},
                  "R6_sk_table": sk_table, "calibration_rpm": cond_rpm, "runtime_s": time.time() - t0,
                  "best_balanced_acc": best, "chosen": chosen["variant"]})
    with open(out / "e8_remedies.jsonl", "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"kind": "setup", **setup}, default=float) + "\n")
        fh.write(json.dumps({"kind": "reference_e7_1s", **{k: e7ref[k] for k in e7ref}}) + "\n")
        for r in rows:
            fh.write(json.dumps({"kind": "variant", **r}) + "\n")
    write_md(out, setup, e7ref, rows, chosen, conds)
    print((out / "e8_remedies.md").read_text(encoding="utf-8")[:6000])


def _row(label, r, conds):
    pc = " | ".join(f"{100 * r['per_condition'][c]:.1f}" for c in conds)
    return (f"| {label} | {100 * r['balanced_acc_3']:.1f} | " + " / ".join(f"{100 * x:.1f}" for x in r["recall"]) +
            f" | {100 * r['pred_ball_frac']:.1f} | {pc} |")


def write_md(out, s, e7, rows, chosen, conds):
    sl = s["slip"]
    L = ["# E8 / A3: remedies for envelope-spectrum interference (Paderborn dev split)", "",
         "Generated by `scripts/e8_remedies.py` from `e8_remedies.jsonl`. Dev split only (test split never loaded). "
         "Scoring as E7's DAES rule: calibration = healthy measurements 1-12 (144 records), evaluation = healthy 13-20 "
         "and all faulty measurements (96 / 400 / 480 records), one decision per whole record (about 4 s). "
         "3-class balanced accuracy; a ball decision counts as wrong. Chance = 33.3 %.", "",
         "## Settings fixed before scoring", "",
         f"* s_max = {100 * sl['s_max']:.2f} %, eps = {100 * sl['eps']:.2f} %: 5th / 95th percentile of the defect-peak "
         f"offset in the {sl['n']} CWRU drive-end Phase 1 records diagnosed correctly (min {sl['min_pct']:.2f} %, median "
         f"{sl['median_pct']:.2f} %, max {sl['max_pct']:.2f} %).",
         f"* R2 lines fixed in Hz (calibration records only, {s['fixed_lines_from_n_records']} records): "
         + ", ".join(f"{f:.2f}" for f in s["fixed_lines_hz"]) + " Hz.",
         f"* R6 band: {s['R6_band']['f_lo']:.0f}-{s['R6_band']['f_hi']:.0f} Hz (window {s['R6_band']['nperseg']}, mean "
         f"healthy SK {s['R6_band']['mean_sk']:.2f}).",
         f"* Plain path vs comb(daes(whole record)): max abs difference {s['exactness_max_abs_diff_vs_daes_comb']:.2g}.", "",
         "R4 gates (separable teeth, h = 1, 2, 3; channels BPFI / BPFO / 2BSF):", "",
         "| Condition | BPFI | BPFO | 2BSF |", "|---|---|---|---|"]
    for c in conds:
        g = s["gates"][c]
        L.append(f"| {c} | " + " | ".join("".join("Y" if v else "n" for v in g[i]) for i in range(3)) + " |")
    L += ["", "KA01 (outer race, the one bearing E7 detects): offset of the largest SES level within +/-3 % of h BPFO "
          "from h BPFO, over its 80 whole records (median [P5, P95]): "
          + "; ".join(f"h={h}: {s['KA01_peak_offsets_pct'][f'BPFO_h{h}_offset_pct']['median']:+.2f} % "
                      f"[{s['KA01_peak_offsets_pct'][f'BPFO_h{h}_offset_pct']['p5']:+.2f}, "
                      f"{s['KA01_peak_offsets_pct'][f'BPFO_h{h}_offset_pct']['p95']:+.2f}]" for h in (1, 2, 3)) + ".", "",
          "## All variants", "",
          f"Best balanced accuracy {100 * s['best_balanced_acc']:.1f} %. Chosen by the pre-set rule (fewest remedies "
          f"within 1 pp of the best): **{chosen['variant']}**.", "",
          "| Variant | balanced acc. (%) | recall H / I / O (%) | ball (%) | " + " | ".join(conds) + " |",
          "|---|---|---|---|" + "---|" * len(conds),
          _row("E7 DAES rule, 1.0-s intervals (reference)", e7, conds)]
    plain = next(r for r in rows if r["n_remedies"] == 0)
    L.append(_row("whole record, no remedy (reference)", plain, conds))
    for r in sorted(rows, key=lambda r: (r["n_remedies"] > 1, -r["balanced_acc_3"])):
        if r is plain:
            continue
        L.append(_row(("**" + r["variant"] + "**") if r is chosen else r["variant"], r, conds))
    L += ["", "Rows: references, then single remedies, then combinations, each block sorted by balanced accuracy.", "",
          "## Per bearing (accuracy %, evaluation records)", ""]
    bs = sorted(plain["per_bearing"])
    L += ["| Variant | " + " | ".join(bs) + " |", "|---|" + "---|" * len(bs)]
    for lab, r in [("E7 1.0 s", e7), ("whole record", plain), (chosen["variant"], chosen)]:
        L.append(f"| {lab} | " + " | ".join(f"{100 * r['per_bearing'][b]:.0f}" for b in bs) + " |")
    (out / "e8_remedies.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
