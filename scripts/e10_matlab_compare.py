"""E10 / 1.3 and 4.2: compare the MATLAB re-implementation (matlab/verify_p1.m) with Python (pdm.p1).

Inputs (written by scripts/e10_matlab_prep.py and verify_p1.m):
  results/phase3/<name>_python.csv, <name>_params.json, <name>_matlab.csv,
  <name>_matlab_calibration.csv and, if present, <name>_single_matlab.csv (MATLAB fed single
  precision, as Python stores the vibration).
Reported: max |difference| of speed, tooth evidence (all 9 teeth and the separable ones), channel
values and max z; decision agreement on the 112 check records (and the 144 calibration records);
recomputed calibration (mean, SD, threshold with numpy's linear percentile) vs Python; every
record whose decision differs, with both max z and the threshold.

Usage:  python scripts/e10_matlab_compare.py [--name e10_matlab]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

TEETH = [f"E_{d}_h{h}" for d in ("BPFI", "BPFO", "2BSF") for h in (1, 2, 3)]
CH = ["C_BPFI", "C_BPFO", "C_2BSF"]


def read(path):
    with open(path, newline="") as f:
        return {r["record"]: r for r in csv.DictReader(f)}


def num(r, k):
    v = r[k]
    return float("nan") if v in ("", "NaN", "nan") else float(v)


def compare(py, ml, params, recs):
    conds = params["conditions"]
    G = {c: np.array(g, bool) for c, g in zip(conds, params["gates"])}
    d = {"rpm": [], "teeth_all": [], "teeth_separable": [], "channels": [], "maxz": []}
    dis = []
    for s in recs:
        p, m = py[s], ml[s]
        c = "_".join(s.split("_")[:3])
        d["rpm"].append(abs(num(p, "rpm") - num(m, "rpm")))
        e = np.array([num(p, k) - num(m, k) for k in TEETH]).reshape(3, 3)
        d["teeth_all"].append(np.abs(e).max())
        d["teeth_separable"].append(np.abs(e[G[c]]).max())
        ch = np.array([num(p, k) - num(m, k) for k in CH])
        d["channels"].append(np.nanmax(np.abs(ch)))
        zp, zm = num(p, "maxz"), num(m, "maxz")
        d["maxz"].append(abs(zp - zm))
        if int(float(p["pred"])) != int(float(m["pred"])):
            dis.append({"record": s, "pred_python": int(float(p["pred"])), "pred_matlab": int(float(m["pred"])),
                        "maxz_python": zp, "maxz_matlab": zm,
                        "threshold": params["threshold"][conds.index(c)]})
    agree = 1 - len(dis) / len(recs)
    return {k: float(np.max(v)) for k, v in d.items()}, agree, dis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="e10_matlab")
    a = ap.parse_args()
    out = Path("results/phase3")
    params = json.loads((out / f"{a.name}_params.json").read_text())
    py = read(out / f"{a.name}_python.csv")
    lst = json.loads(Path("configs/e10_matlab_records.json").read_text())
    res = {"pipeline": params["pipeline"], "runs": {}}
    for tag, fn in (("double", f"{a.name}_matlab.csv"), ("single", f"{a.name}_single_matlab.csv")):
        if not (out / fn).exists():
            continue
        ml = read(out / fn)
        res["runs"][tag] = {part: dict(zip(("max_abs_diff", "decision_agreement", "disagreements"),
                                           compare(py, ml, params, lst[part])))
                            for part in ("check", "calibration")}
    with open(out / f"{a.name}_matlab_calibration.csv", newline="") as f:
        cal = list(csv.DictReader(f))
    cc = []
    for row in cal:
        i = params["conditions"].index(row["condition"])
        mu = [float(row[f"mean_{k}"]) if row[f"mean_{k}"] not in ("", "NaN") else np.nan for k in ("BPFI", "BPFO", "2BSF")]
        sd = [float(row[f"sd_{k}"]) if row[f"sd_{k}"] not in ("", "NaN") else np.nan for k in ("BPFI", "BPFO", "2BSF")]
        pm = [np.nan if v is None else v for v in params["mean"][i]]
        ps = [np.nan if v is None else v for v in params["sd"][i]]
        cc.append({"condition": row["condition"], "threshold_python": params["threshold"][i],
                   "threshold_matlab": float(row["threshold"]),
                   "threshold_diff": abs(params["threshold"][i] - float(row["threshold"])),
                   "mean_max_diff": float(np.nanmax(np.abs(np.array(mu) - pm))),
                   "sd_max_diff": float(np.nanmax(np.abs(np.array(sd) - ps)))})
    res["calibration"] = cc
    # which side differs: Python in float64 (the stored float32 vibration promoted before the FFT)
    from pdm import p1
    from pdm.bearing import BearingGeometry
    from pdm.datasets import paderborn as P
    n, dd, D, al = params["geometry"]
    g = BearingGeometry("p1", int(n), dd, D, al)
    ml = read(out / f"{a.name}_matlab.csv")
    M = {f"{m.condition}_{m.bearing}_{m.index}": m for m in P.load("dev", bearings_only=sorted({s.split("_")[3] for s in lst["check"]}))}
    d64, d32 = [], []
    for s in lst["check"]:
        e64 = p1.tooth_evidence(M[s].x.astype(np.float64), M[s].rpm, {"e": (g, params["s_max"], params["eps"])})["e"].ravel()
        em = np.array([num(ml[s], k) for k in TEETH]); ep = np.array([num(py[s], k) for k in TEETH])
        d64.append(np.abs(e64 - em).max()); d32.append(np.abs(e64 - ep).max())
    res["float64_check"] = {"python64_vs_matlab_double": float(max(d64)), "python64_vs_python32": float(max(d32))}
    # Python float64 on the ORIGINAL .mat data (as MATLAB reads it), and the DC bin of the pre-whitening
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fetch_paderborn import channels
    from pdm.dsp import remedies as R
    dmat, ddc, w0 = [], [], []
    for s in lst["check"][::8]:
        ch = channels(Path("data/paderborn_mat_subset", s.split("_")[3], f"{s}.mat"))
        x, rpm = ch["vibration_1"][1], ch["speed"][1].mean()
        e = p1.tooth_evidence(x, rpm, {"e": (g, params["s_max"], params["eps"])})["e"].ravel()
        dmat.append(np.abs(e - np.array([num(ml[s], k) for k in TEETH])).max())
        X0 = abs(np.fft.rfft(x - x.mean())[0]); w0.append(X0 / (X0 + 1e-12))
        rf = R.np.fft.rfft
        R.np.fft.rfft = lambda v, n=None, _rf=rf, _N=len(x): (lambda o: (o.__setitem__(0, 0) or o) if n is None and len(v) == _N else o)(_rf(v, n))
        try:
            e0 = p1.tooth_evidence(x, rpm, {"e": (g, params["s_max"], params["eps"])})["e"].ravel()
        finally:
            R.np.fft.rfft = rf
        ddc.append(np.abs(e - e0).max())
    margins = [abs(num(py[s], "maxz") - params["threshold"][params["conditions"].index("_".join(s.split("_")[:3]))])
               for s in lst["check"]]
    res["min_decision_margin_maxz"] = float(min(margins))
    res["mat_check"] = {"n": len(dmat), "python64_mat_vs_matlab_double": float(max(dmat)),
                        "dc_bin_effect": float(max(ddc)), "W0_min": float(min(w0)), "W0_max": float(max(w0))}
    (out / f"{a.name}_compare.json").write_text(json.dumps(res, indent=1))
    L = [f"# MATLAB vs Python: P1 rule ({params['pipeline']})", "",
         f"Generated by `scripts/e10_matlab_compare.py` from `{a.name}_python.csv` (pdm.p1) and `{a.name}_matlab.csv` "
         "(`matlab/verify_p1.m`, written from the specification, reading the original Paderborn .mat files). Records "
         "fixed in `configs/e10_matlab_records.json`: 112 check records (measurements 13 and 20 of every dev bearing "
         "and condition) and the 144 healthy calibration records. MATLAB takes the gate table and, for the decision, "
         "the Python calibration as numbers; it recomputes the calibration separately.", "",
         "## Evidence and decisions", "",
         "| MATLAB precision | records | max abs diff: speed (rpm) | teeth (all 9) | separable teeth | channels | max z | "
         "decision agreement |", "|---|---|---|---|---|---|---|---|"]
    for tag, rr in res["runs"].items():
        for part, r in rr.items():
            md = r["max_abs_diff"]
            L.append(f"| {tag} | {part} ({len(lst[part])}) | {md['rpm']:.2g} | {md['teeth_all']:.2g} | "
                     f"{md['teeth_separable']:.2g} | {md['channels']:.2g} | {md['maxz']:.2g} | "
                     f"{100 * r['decision_agreement']:.1f} % |")
    for tag, rr in res["runs"].items():
        for part, r in rr.items():
            for d in r["disagreements"]:
                L.append(f"\n* {tag} / {part}: {d['record']}: Python {d['pred_python']} (max z {d['maxz_python']:.4f}), "
                         f"MATLAB {d['pred_matlab']} (max z {d['maxz_matlab']:.4f}), threshold {d['threshold']:.4f}.")
    L += ["", "## Calibration recomputed in MATLAB (numpy-style linear percentile)", "",
          "| Condition | threshold Python | threshold MATLAB | abs diff | max abs diff of mean | of SD |",
          "|---|---|---|---|---|---|"]
    L += [f"| {c['condition']} | {c['threshold_python']:.6f} | {c['threshold_matlab']:.6f} | {c['threshold_diff']:.2g} | "
          f"{c['mean_max_diff']:.2g} | {c['sd_max_diff']:.2g} |" for c in cc]
    fc = res["float64_check"]
    L += ["", "## Which side differs", "",
          f"Python re-run in float64 (the stored float32 vibration promoted before the FFT) vs MATLAB double: max abs "
          f"tooth difference {fc['python64_vs_matlab_double']:.2g} over the 112 check records; Python float64 vs the "
          f"Python pipeline as used (float32 FFT on the stored float32 vibration): {fc['python64_vs_python32']:.2g}. "
          "Most of the difference in the table above therefore comes from the Python pipeline computing the "
          "pre-whitening FFT in single precision (numpy >= 2 keeps float32), not from a difference in the method.",
          "",
          f"Python in float64 on the original .mat data ({res['mat_check']['n']} check records, every 8th) vs MATLAB double: "
          f"max abs tooth difference {res['mat_check']['python64_mat_vs_matlab_double']:.2g}. The remaining difference is "
          "the DC bin of the pre-whitening: after the mean is removed, X[0] is rounding noise (about 1e-12), so "
          f"X[0] / (|X[0]| + 1e-12) takes an arbitrary magnitude ({res['mat_check']['W0_min']:.2f}-"
          f"{res['mat_check']['W0_max']:.2f} here) that depends on the FFT's rounding. Setting that bin to 0 in Python "
          f"moves the evidence by up to {res['mat_check']['dc_bin_effect']:.2g}. Neither side is wrong: the specification "
          "(and pdm.dsp.daes) whitens a bin that is numerically zero. The smallest distance of a check record's max z "
          f"from its threshold is {res['min_decision_margin_maxz']:.3g}, against a max-z difference of at most "
          f"{max(r['check']['max_abs_diff']['maxz'] for r in res['runs'].values()):.2g} between the implementations; "
          "the frozen pipeline keeps the specification unchanged."]
    (out / f"{a.name}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
