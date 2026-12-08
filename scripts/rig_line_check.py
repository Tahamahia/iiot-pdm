"""EXPLORATORY follow-up to part c of results/phase3c/exploratory/EXPLORATORY.md (post-3c policy).

Everything here is exploratory: it is computed after the single final run, it cannot change any
reported number, and nothing in it selects a setting. The frozen interferer list (the 27 fixed
lines of configs/final_test_v1.json, shaft orders 1..30, multiples of f_e = 4 f_r) is only read and
is not changed. The test split is loaded under the post-3c policy in CLAUDE.md (PDM_UNLOCK_TEST=1
set by the caller only around this run). Outputs go to results/phase3c/exploratory/ only, every
file headed EXPLORATORY.

Hypothesis (part c): the h = 3 peaks found at -0.93 % of 3 BPFI and at +1.4..+1.6 % of 3 BPFO
(D = 28.55 mm) are not the test bearing's defect lines but a second kinematic family with
r' = d/D cos(phi) = 0.225 and n = 8 rolling elements (e.g. another bearing of the rig):

    BPFO' = n/2 (1 - r') f_r = 3.10 f_r,   BPFI' = n/2 (1 + r') f_r = 4.90 f_r
    h = 1, 2, 3:  3.10, 6.20, 9.30 x f_r (outer family) and 4.90, 9.80, 14.70 x f_r (inner family).

Measurement, per record (spectrum of scripts/e10_geometry.record_peaks: pdm.dsp.remedies.spectrum,
CPW + squared envelope + Hann, zero-padded FFT, kept up to 25.5 orders; f_r = the record's mean
measured shaft speed / 60, T_rec = record length):
  * for each order o: S_max = largest S within +/-1 bin (1 bin = 1 / T_rec Hz) of o f_r;
  * prominence = 10 log10(S_max / median of S within +/-10 Hz of that bin) (dB over the local
    median, as e10_geometry.record_peaks).
Lines: the six rig orders above, and next to them the 6203's own lines at D = 28.55 mm, contact
angle 0 (BPFI = 4.946, BPFO = 3.054 orders, h = 1..3), measured the same way.
Records: all 80 records (4 conditions x 20) of the healthy bearings (dev K001-K003, test K004-K006)
and of every faulty bearing (dev and test).
Also reported (context, not part of the verdict): distance in bins from each line to the nearest
frozen interferer at the record's speed, flagged if < 2 bins (inside the Hann main lobe).

VERDICT RULE (fixed here, before the first run): for each of the two rig lines 9.30 x f_r and
14.70 x f_r separately, pooled over all 480 healthy records (6 bearings x 4 conditions x 20): if
the prominence is >= 10 dB in at least half of these records (>= 240), the line is classified as
a rig interferer; otherwise as fault-related. Nothing else enters the verdict.

Usage:  PDM_UNLOCK_TEST=1 python scripts/rig_line_check.py      (owner-authorized, post-3c policy)
        python scripts/rig_line_check.py --md-only              (rig_line_check.md from the jsonl)
Outputs: results/phase3c/exploratory/rig_line_check.{jsonl,md}
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e10_geometry as E10                                       # noqa: E402
from final_test import CONFIG, sha_file                          # noqa: E402

from pdm.datasets import paderborn as P                          # noqa: E402
from pdm.dsp import remedies as R                                # noqa: E402

OUT = Path("results/phase3c/exploratory")
JSONL = OUT / "rig_line_check.jsonl"
MD = OUT / "rig_line_check.md"
HEADER = ("EXPLORATORY (post-3c follow-up to part c): computed after the single final run; cannot change any "
          "reported number; nothing here selects a setting; the frozen interferer list is not changed.")
R_RIG, N_RIG = 0.225, 8
RIG = {"BPFO' h1": 3.10, "BPFO' h2": 6.20, "BPFO' h3": 9.30, "BPFI' h1": 4.90, "BPFI' h2": 9.80, "BPFI' h3": 14.70}
OWN = {f"{d} h{h}": h * E10.O28[d] for d in ("BPFO", "BPFI") for h in (1, 2, 3)}
LINES = {**RIG, **OWN}
NAMES = list(LINES)
VERDICT_LINES = ("BPFO' h3", "BPFI' h3")
MIN_DB, MIN_FRAC = 10.0, 0.5
HEALTHY = ("K001", "K002", "K003", "K004", "K005", "K006")
LOG: list[str] = []


def log(msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    LOG.append(line)
    print(line, flush=True)


def measure(args):
    """Prominence (dB) at every line of LINES, and distance (bins) to the nearest frozen interferer."""
    x, rpm = args
    fr, Trec = rpm / 60.0, len(x) / E10.FS
    f, S = R.spectrum(x, E10.FS)
    top = np.searchsorted(f, 25.5 * fr)
    f, S = f[:top], S[:top]
    I = E10.interferers_hz(fr)
    prom, dist = [], []
    for o in LINES.values():
        fc = o * fr
        i0, i1 = np.searchsorted(f, fc - 1 / Trec, "left"), np.searchsorted(f, fc + 1 / Trec, "right")
        i = i0 + int(np.argmax(S[i0:i1]))
        nb = (f >= f[i] - 10) & (f <= f[i] + 10)
        prom.append(float(10 * np.log10(S[i] / np.median(S[nb]))))
        dist.append(float(np.abs(I - fc).min() * Trec))
    return prom, dist


def stats(p: np.ndarray) -> dict:
    return {"n": int(len(p)), "median_db": float(np.median(p)), "frac_ge10": float(np.mean(p >= MIN_DB))}


def group_of(b: str, split: str) -> str:
    return f"{split} {'healthy' if b.startswith('K0') else ('outer' if b.startswith('KA') else 'inner')}"


def run() -> list[dict]:
    if os.environ.get("PDM_UNLOCK_TEST") != "1":
        sys.exit("REFUSED: this EXPLORATORY run reads the test split; it needs PDM_UNLOCK_TEST=1 set by the caller "
                 "(post-3c policy, owner's authorization)")
    t0 = time.time()
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    hdr = {"EXPLORATORY": HEADER, "head": head, "config": CONFIG.as_posix(), "config_sha256_lf": sha_file(CONFIG),
           "lines": LINES, "rig": {"r": R_RIG, "n": N_RIG}, "verdict_rule": {
               "lines": list(VERDICT_LINES), "records": "all healthy records (K001-K006), pooled",
               "min_db": MIN_DB, "min_fraction": MIN_FRAC,
               "rule": "prominence >= 10 dB in >= half of the healthy records -> rig interferer, else fault-related"},
           "window": "+/-1 bin (1/T_rec) around o f_r; prominence 10 log10(S_max / median S within +/-10 Hz)"}
    log("EXPLORATORY rig-line check; the test split is loaded under the post-3c policy (CLAUDE.md)")
    recs = []
    with ProcessPoolExecutor(8) as ex:
        for split in ("dev", "test"):
            for b in P.bearings(split):
                M = P.load(split, bearings_only=[b])
                res = list(ex.map(measure, [(m.x, m.rpm) for m in M], chunksize=4))
                recs += [{"split": split, "bearing": b, "cond": m.condition, "index": m.index, "rpm": m.rpm,
                          "n": int(len(m.x)), "prom_db": p, "intf_bins": d} for m, (p, d) in zip(M, res)]
                log(f"{split} {b}: {len(M)} records")
    hdr["runtime_s"] = time.time() - t0
    return [hdr] + summarise(recs) + [{"records": recs}]


def summarise(recs: list[dict]) -> list[dict]:
    P_ = np.array([r["prom_db"] for r in recs])
    Dn = np.array([r["intf_bins"] for r in recs])
    bear = np.array([r["bearing"] for r in recs])
    cond = np.array([r["cond"] for r in recs])
    split = np.array([r["split"] for r in recs])
    conds = sorted(set(cond))
    per_bc = []
    for b in dict.fromkeys(bear):
        for c in conds:
            s = (bear == b) & (cond == c)
            per_bc.append({"bearing": b, "split": str(split[s][0]), "group": group_of(b, str(split[s][0])), "cond": c,
                           "lines": {k: stats(P_[s, j]) for j, k in enumerate(NAMES)}})
    groups = {}
    for g in dict.fromkeys(group_of(b, s) for b, s in zip(bear, split)):
        s = np.array([group_of(b, sp) == g for b, sp in zip(bear, split)])
        groups[g] = {"bearings": sorted(set(bear[s])), "lines": {k: stats(P_[s, j]) for j, k in enumerate(NAMES)},
                     "per_condition": {c: {k: stats(P_[s & (cond == c), j]) for j, k in enumerate(NAMES)} for c in conds}}
    hs = np.isin(bear, HEALTHY)
    verdict = {}
    for k in VERDICT_LINES:
        j = NAMES.index(k)
        n_ge = int(np.sum(P_[hs, j] >= MIN_DB))
        frac = n_ge / int(hs.sum())
        verdict[k] = {"order": LINES[k], "healthy_records": int(hs.sum()), "n_ge10": n_ge, "frac_ge10": frac,
                      "median_db": float(np.median(P_[hs, j])),
                      "per_condition_frac_ge10": {c: float(np.mean(P_[hs & (cond == c), j] >= MIN_DB)) for c in conds},
                      "verdict": "rig interferer" if frac >= MIN_FRAC else "fault-related"}
    prox = {c: {k: {"median_bins": float(np.median(Dn[cond == c, j])), "min_bins": float(Dn[cond == c, j].min()),
                    "lt2_frac": float(np.mean(Dn[cond == c, j] < 2))} for j, k in enumerate(NAMES)} for c in conds}
    return [{"part": "verdict", "verdict": verdict}, {"part": "groups", "groups": groups},
            {"part": "per_bearing_condition", "rows": per_bc}, {"part": "interferer_proximity", "conditions": prox}]


def write_md():
    L = [json.loads(l) for l in JSONL.read_text(encoding="utf-8").splitlines()]
    hdr, V, G, BC, PX = L[0], L[1]["verdict"], L[2]["groups"], L[3]["rows"], L[4]["conditions"]
    nrec = len(L[5]["records"])
    rig, own = list(RIG), list(OWN)

    def cell(s):
        return f"{s['median_db']:.1f} / {100 * s['frac_ge10']:.0f}"

    o = ["# EXPLORATORY: rig-line check (follow-up to part c)", "",
         f"**{hdr['EXPLORATORY']}**", "",
         f"Generated by `scripts/rig_line_check.py` from `rig_line_check.jsonl` (line numbers below refer to it). "
         f"Config `{hdr['config']}` (LF-normalised sha256 {hdr['config_sha256_lf'][:12]}) only read; HEAD {hdr['head'][:7]}; "
         f"{nrec} records; runtime {hdr['runtime_s'] / 60:.1f} min.", "",
         "**Hypothesis.** The h = 3 peaks of part c (-0.93 % of 3 BPFI, +1.4 to +1.6 % of 3 BPFO at D = 28.55 mm) belong "
         "to a second kinematic family with d/D cos(phi) = 0.225 and 8 rolling elements: BPFO' = 3.10, 6.20, 9.30 x f_r "
         "and BPFI' = 4.90, 9.80, 14.70 x f_r (h = 1, 2, 3).", "",
         "**Measurement.** Per record: SES of `scripts/e10_geometry.record_peaks` (CPW, squared envelope, Hann, "
         "zero-padded FFT), f_r = the record's mean measured speed / 60; at each order the largest S within +/-1 bin "
         "(1 / T_rec Hz) of o f_r; prominence = 10 log10(S_max / median S within +/-10 Hz). The 6203's own lines "
         "(D = 28.55 mm, contact angle 0: BPFO 3.054, BPFI 4.946 orders, h = 1..3) are measured the same way.", "",
         "**Verdict rule (fixed in the script before the first run).** For 9.30 x f_r and 14.70 x f_r separately, over "
         "all 480 healthy records (K001-K006, 4 conditions x 20 each): prominence >= 10 dB in at least half of them -> "
         "rig interferer; otherwise fault-related.", "",
         "## Verdict (line 2)", "",
         "| Line | order | healthy records | >= 10 dB | fraction | median prominence (dB) | per condition: fraction >= 10 dB | verdict |",
         "|---|---|---|---|---|---|---|---|"]
    for k, v in V.items():
        pc = "; ".join(f"{c} {100 * f:.0f} %" for c, f in v["per_condition_frac_ge10"].items())
        o.append(f"| {k} | {v['order']:.2f} x f_r | {v['healthy_records']} | {v['n_ge10']} | {100 * v['frac_ge10']:.1f} % | "
                 f"{v['median_db']:.1f} | {pc} | **{v['verdict']}** |")
    o += ["", "## Groups, all conditions (line 3)", "", "Cell: median prominence (dB) / records >= 10 dB (%).", ""]
    for title, names in (("Rig family (r' = 0.225)", rig), ("Own lines (6203, D = 28.55 mm)", own)):
        o += [f"### {title}", "", "| Group | bearings | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
        for g, d in G.items():
            o.append(f"| {g} | {', '.join(d['bearings'])} | " + " | ".join(cell(d["lines"][k]) for k in names) + " |")
        o.append("")
    o += ["### Healthy groups per condition (line 3, `per_condition`)", "",
          "| Group | condition | " + " | ".join(rig + own) + " |", "|---|---|" + "---|" * (len(rig) + len(own))]
    for g, d in G.items():
        if "healthy" in g:
            for c, s in d["per_condition"].items():
                o.append(f"| {g} | {c} | " + " | ".join(cell(s[k]) for k in rig + own) + " |")
    o += ["", "## Per bearing and condition (line 4)", "", "Cell: median prominence (dB) / records >= 10 dB (%); 20 records each.", ""]
    for title, names in (("Rig family (r' = 0.225)", rig), ("Own lines (6203, D = 28.55 mm)", own)):
        o += [f"### {title}", "", "| Bearing | split | condition | " + " | ".join(names) + " |", "|---|---|---|" + "---|" * len(names)]
        for r in BC:
            o.append(f"| {r['bearing']} | {r['split']} | {r['cond']} | " + " | ".join(cell(r["lines"][k]) for k in names) + " |")
        o.append("")
    o += ["## Distance to the nearest frozen interferer (line 5)", "",
          "Bins of 1 / T_rec at each record's speed (shaft orders 1..30, the 27 fixed lines, m x 4 f_r); median over the "
          "condition's records, and the fraction of records < 2 bins (inside the Hann main lobe: the interferer can leak "
          "into the +/-1-bin window). Context only, not part of the verdict.", "",
          "| Condition | " + " | ".join(rig + own) + " |", "|---|" + "---|" * (len(rig) + len(own))]
    for c, d in PX.items():
        o.append(f"| {c} | " + " | ".join(f"{d[k]['median_bins']:.1f}" + (f" ({100 * d[k]['lt2_frac']:.0f} % < 2)"
                                                                           if d[k]["lt2_frac"] > 0 else "") for k in rig + own) + " |")
    o += ["", "Per-record values (bearing, condition, measurement, speed, prominence at every line, interferer distance): "
          "line 6 (`records`).", ""]
    MD.write_text("\n".join(o) + "\n", encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--md-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.md_only:
        lines = run()
        JSONL.write_text("\n".join(json.dumps(x, default=float) for x in lines) + "\n", encoding="utf-8")
        log(f"wrote {JSONL.as_posix()}")
    write_md()
    print(MD.read_text(encoding="utf-8")[:4000])


if __name__ == "__main__":
    main()
