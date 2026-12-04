"""E10 / 1.2: K002, a data defect or real healthy variability? (dev split only, no method change)

In P2 (E9) the held-out healthy bearing K002 was classified correctly in 0 % of its records. This
script collects the evidence:
  (a) P2 predictions of K002's records in its held-out fold (fold 1), per condition, for
      LogReg_DAES and each WDCNN seed (results/phase3/e10_p2_records.jsonl);
  (b) K002 vs K001 + K003 per condition, all 20 measurements of each:
      * RMS and kurtosis of the vibration (from e10_data_audit.jsonl);
      * the 18 DAES features of P2 (scripts/e9_p2_dev_cv.evidence: comb-cell and tooth value per
        channel and harmonic), standardised per condition with the mean / SD of K001 + K003:
        mean z of K002 per feature (|z| > 2 marked);
      * envelope-spectrum census lines (pdm.p1.census_peaks / group_peaks: >= 10 dB, >= 50 % of
        the group's records) present in one group and not within Delta f = 1/T of any line of
        the other;
  (c) side channels (speed, torque, force, temperature) of K002 vs K001 + K003;
  (d) the bearings' documentation (e10_bearing_metadata.json).
The verdict at the end of the report is written from these numbers.

Output: results/phase3/e10_k002.md, e10_k002.jsonl.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e9_p2_dev_cv import FEATURES, evidence                     # noqa: E402

from pdm import p1                                              # noqa: E402
from pdm.datasets import paderborn as P                         # noqa: E402

REF = ["K001", "K003"]
CLS = ["healthy", "inner", "outer"]


def _census(args):
    x, fs, rpm = args
    return p1.census_peaks(x, fs, rpm)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path("results/phase3")
    conds = list(P.split_config()["conditions"])
    # (a) P2 predictions
    rec = [json.loads(l) for l in open(out / "e10_p2_records.jsonl")]
    rec = [r for r in rec if r["kind"] == "record" and r["bearing"] == "K002"]
    pred = {}
    for r in rec:
        key = (r["model"], r["seed"])
        pred.setdefault(key, {c: [0, 0, 0] for c in conds})[r["condition"]][r["pred"]] += 1
    # (b) features
    M = P.load("dev", bearings_only=["K001", "K002", "K003"], side=("speed",))
    e8 = json.loads(open(out / "e8_remedies.jsonl").readline())
    s_max, eps = e8["slip"]["s_max"], e8["slip"]["eps"]
    with ProcessPoolExecutor(8) as ex:
        X = np.stack(list(ex.map(evidence, [(m.x, m.rpm, s_max, eps) for m in M], chunksize=4)))
        cen = list(ex.map(_census, [(m.x, m.fs, float(m.side["speed"][0].mean())) for m in M], chunksize=4))
    bear = np.array([m.bearing for m in M]); cond = np.array([m.condition for m in M])
    audit = {(r["bearing"], r["condition"], r["index"]): r for r in map(json.loads, open(out / "e10_data_audit.jsonl"))
             if r["kind"] == "record"}
    feat, lines, scal = {}, {}, {}
    for c in conds:
        ref = (cond == c) & np.isin(bear, REF); k2 = (cond == c) & (bear == "K002")
        mu, sd = X[ref].mean(0), X[ref].std(0) + 1e-9
        feat[c] = ((X[k2] - mu) / sd).mean(0).tolist()
        dF = 1 / np.median([cen[i]["T_s"] for i in np.flatnonzero(cond == c)])
        tol = 2 * p1.FS / p1.CENSUS_NFFT
        for i in np.flatnonzero(cond == c):
            cen[i]["condition"] = c
        g_ref = p1.group_peaks([cen[i] for i in np.flatnonzero(ref)], tol)
        g_k2 = p1.group_peaks([cen[i] for i in np.flatnonzero(k2)], tol)
        only_k2 = [g for g in g_k2 if not any(abs(g["hz"] - h["hz"]) <= dF for h in g_ref)]
        only_ref = [g for g in g_ref if not any(abs(g["hz"] - h["hz"]) <= dF for h in g_k2)]
        fr = np.mean([m.rpm for m, cc in zip(M, cond) if cc == c]) / 60
        lines[c] = {"n_k002": len(g_k2), "n_ref": len(g_ref),
                    "only_k002": [{**g, "order": g["hz"] / fr} for g in only_k2],
                    "only_ref": [{**g, "order": g["hz"] / fr} for g in only_ref]}
        sc = {}
        for name, key in (("RMS", "rms"), ("kurtosis", "kurtosis"), ("speed SD (rpm)", "speed_sd"),
                          ("torque (N m)", "torque_mean"), ("force (N)", "force_mean"), ("temperature (degC)", "temp_mean")):
            v = {b: [audit[(b, c, i)][key] for i in range(1, 21)] for b in ("K001", "K002", "K003")}
            sc[name] = {b: [float(np.median(x)), float(np.min(x)), float(np.max(x))] for b, x in v.items()}
        scal[c] = sc
    meta = {r["bearing"]: r for r in json.loads((out / "e10_bearing_metadata.json").read_text())}
    res = {"p2_predictions": {f"{m}_seed{s}" if s >= 0 else m: v for (m, s), v in pred.items()},
           "feature_z": feat, "features": FEATURES, "census_lines": lines, "scalars": scal,
           "metadata": {b: meta[b] for b in ("K001", "K002", "K003", "K004", "K005", "K006")}}
    (out / "e10_k002.jsonl").write_text(json.dumps(res) + "\n", encoding="utf-8")
    write_md(out, res, conds)
    print((out / "e10_k002.md").read_text(encoding="utf-8"))


def write_md(out, r, conds):
    L = ["# E10 / 1.2: K002, data defect or real healthy variability?", "",
         "Generated by `scripts/e10_k002.py` from `e10_k002.jsonl` (dev split only).", "",
         "## (a) P2 predictions for K002's records (held out in fold 1)", "",
         "Counts healthy / inner / outer of the 20 records per condition.", "",
         "| Model | " + " | ".join(conds) + " | total H / I / O |", "|---|" + "---|" * (len(conds) + 1)]
    for m, v in r["p2_predictions"].items():
        tot = np.sum([v[c] for c in conds], 0)
        L.append(f"| {m} | " + " | ".join(" / ".join(map(str, v[c])) for c in conds) + f" | {' / '.join(map(str, tot))} |")
    L += ["", "## (b1) Vibration level and side channels (median, min–max over the 20 records)", "",
          "| Condition | quantity | K001 | K002 | K003 |", "|---|---|---|---|---|"]
    for c in conds:
        for q, v in r["scalars"][c].items():
            L.append(f"| {c} | {q} | " + " | ".join(f"{v[b][0]:.4g} ({v[b][1]:.4g}–{v[b][2]:.4g})" for b in ("K001", "K002", "K003")) + " |")
    L += ["", "## (b2) The 18 P2 DAES features of K002, standardised on K001 + K003 (mean z per condition)", "",
          "|z| > 2 in bold.", "", "| Feature | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
    for j, f in enumerate(r["features"]):
        cells = []
        for c in conds:
            z = r["feature_z"][c][j]
            cells.append(f"**{z:+.2f}**" if abs(z) > 2 else f"{z:+.2f}")
        L.append(f"| {f} | " + " | ".join(cells) + " |")
    L += ["", "## (b3) Recurring envelope lines present in one group only", "",
          "| Condition | lines K002 / K001+K003 | only in K002: Hz (order, presence, dB) | only in K001+K003: Hz (order, presence, dB) |",
          "|---|---|---|---|"]
    for c in conds:
        lc = r["census_lines"][c]
        fmt = lambda gs: "; ".join(f"{g['hz']:.2f} ({g['order']:.3f}, {100 * g['presence']:.0f} %, {g['mean_db']:.1f})" for g in gs) or "none"
        L.append(f"| {c} | {lc['n_k002']} / {lc['n_ref']} | {fmt(lc['only_k002'])} | {fmt(lc['only_ref'])} |")
    L += ["", "## (c) Documentation (healthy bearings; test bearings K004–K006 for reference)", "",
          "| Bearing | split | manufacturer | pitch diameter (mm) | run-in (h) | run-in load (N) | run-in speed (rpm) |",
          "|---|---|---|---|---|---|---|"]
    for b, m in r["metadata"].items():
        L.append(f"| {b} | {m['split']} | {m['manufacturer']} | {m['pitch_mm']} | {m['hours']} | {m['load_N']} | {m['speed_rpm']} |")
    sc = r["scalars"]
    ratio = lambda q: [sc[c][q]["K002"][0] / np.mean([sc[c][q]["K001"][0], sc[c][q]["K003"][0]]) for c in conds]
    diff = lambda q: [sc[c][q]["K002"][0] - np.mean([sc[c][q]["K001"][0], sc[c][q]["K003"][0]]) for c in conds]
    nz = lambda kind: sum(abs(r["feature_z"][c][j]) > 2 for c in conds for j, f in enumerate(r["features"])
                          if f.startswith(kind))
    p2 = r["p2_predictions"]
    healthy_pred = int(sum(np.sum([v[c][0] for c in conds]) for v in p2.values()))
    audit = json.loads(open(out / "e10_data_audit.jsonl").readline())
    L += ["", "## Verdict", "",
          "**Not a data defect; a real difference of K002's test run.** The data are sound: no NaN/Inf, no clipping, "
          "no duplicate or mislabelled file, all 80 records present (`e10_data_audit.md`; "
          f"{len(audit['dev_duplicate_mat'])} duplicate groups). But K002's run differs from K001 and K003 in every "
          "condition, consistently over its 20 measurements:", "",
          f"* vibration RMS {min(ratio('RMS')):.2f}–{max(ratio('RMS')):.2f} × the K001/K003 mean, kurtosis "
          f"{min(ratio('kurtosis')):.2f}–{max(ratio('kurtosis')):.2f} ×;",
          f"* within-record speed SD {min(ratio('speed SD (rpm)')):.1f}–{max(ratio('speed SD (rpm)')):.1f} × larger, "
          f"bearing temperature {min(diff('temperature (degC)')):+.1f} to {max(diff('temperature (degC)')):+.1f} degC, "
          f"torque {min(diff('torque (N m)')):+.3f} to {max(diff('torque (N m)')):+.3f} N m;",
          f"* {sum(len(r['census_lines'][c]['only_k002']) for c in conds)} recurring envelope lines (all conditions) "
          f"that K001/K003 do not have, against {sum(len(r['census_lines'][c]['only_ref']) for c in conds)} the other way;",
          f"* {nz('cells')} of 36 comb-cell features (9 × 4 conditions) lie beyond |z| = 2 of K001/K003, but only "
          f"{nz('tooth')} of 36 tooth features: the wide comb windows pick up K002's extra lines, the narrow slip-aware "
          "teeth mostly do not.", "",
          "The documentation gives the same type, manufacturer (IBU) and geometry for the three bearings; K002 had a "
          "19 h run-in at 3000 N and 2900 rpm, K003 1 h, K001 more than 50 h at 1000–3000 N. Which part of the "
          "difference comes from the bearing and which from the rig assembly of that run (each bearing is a separate "
          "mounting; the speed fluctuation and the temperature point to the run, not to the bearing alone) cannot be "
          "separated with these data.", "",
          f"Consequence for P2: in fold 1 the models are trained on K001 and K003 only, so K002 lies outside the healthy "
          f"class they learned; {healthy_pred} of {len(p2) * 80} K002 predictions are healthy (all models). With three "
          "healthy dev bearings, P2 cannot learn the healthy variability between runs. For P1 the same risk is "
          "measured by the leave-one-healthy-bearing-out reference (Part 2)."]
    (out / "e10_k002.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
