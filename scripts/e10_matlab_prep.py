"""E10 / 1.3 and 4.2: inputs for the independent MATLAB re-implementation of the P1 rule.

1. The fixed record list (configs/e10_matlab_records.json):
   * "check": 2 records per dev bearing and condition, measurements 13 and 20 (both outside the
     healthy calibration set 1..12): 14 bearings x 4 conditions x 2 = 112 records;
   * "calibration": the healthy calibration records, K001-K003 measurements 1..12 (144), so that
     MATLAB can recompute the per-condition mean, SD and threshold itself.
2. The original Paderborn .mat files of these records are extracted from the MD5-checked archives
   into data/paderborn_mat_subset/<bearing>/ (MATLAB reads the dataset's own files, not the .npz).
3. The pipeline parameters as numbers (results/phase3/<name>_params.json): defect orders, s_max,
   eps, the gate table per condition, and the Python calibration (mean, SD, threshold per
   condition) computed with pdm.p1 on the 144 calibration records. MATLAB uses the Python
   calibration for the decision check, and recomputes it separately for the threshold check.
4. The Python evidence and decisions of the 112 + 144 records (results/phase3/<name>_python.csv).

--config selects the pipeline: "e8" = the incumbent R3 + R4 + R5 of E8 (1.3); a path to
configs/final_test_v1.json = the frozen pipeline (4.2).

Usage:  python scripts/e10_matlab_prep.py [--config e8] [--name e10_matlab]
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pdm import p1
from pdm.bearing import PADERBORN_6203, BearingGeometry
from pdm.datasets import paderborn as P
from pdm.dsp.daes import DEFECTS

SEVEN_ZIP = next(p for p in (shutil.which("7z"), r"C:\Program Files\7-Zip\7z.exe") if p and Path(p).exists())
LIST = Path("configs/e10_matlab_records.json")


def record_list():
    if LIST.exists():
        return json.loads(LIST.read_text())
    cfg = P.split_config()
    dev = [b for c in cfg["dev"].values() for b in c]
    lst = {"note": "E10 / 1.3: fixed before the MATLAB run. check = measurements 13 and 20 of every dev bearing and "
                   "condition; calibration = K001-K003 measurements 1..12.",
           "check": [f"{c}_{b}_{i}" for b in sorted(dev) for c in cfg["conditions"] for i in (13, 20)],
           "calibration": [f"{c}_{b}_{i}" for b in ("K001", "K002", "K003") for c in cfg["conditions"]
                           for i in range(1, 13)]}
    LIST.write_text(json.dumps(lst, indent=1))
    return lst


def extract(stems, dest=Path("data/paderborn_mat_subset")):
    by_b = {}
    for s in stems:
        by_b.setdefault(s.split("_")[3], []).append(s)
    for b, ss in by_b.items():
        need = [s for s in ss if not (dest / b / f"{s}.mat").exists()]
        if not need:
            continue
        (dest / b).mkdir(parents=True, exist_ok=True)
        subprocess.run([SEVEN_ZIP, "e", "-y", f"-o{dest / b}", str(Path("data/paderborn_raw", f"{b}.rar"))]
                       + [f"{b}\\{s}.mat" for s in need], check=True, capture_output=True)


def pipeline(config: str) -> dict:
    """Geometry, slip window, fixed lines and calibration method of the pipeline to check."""
    if config == "e8":
        e8 = json.loads(open("results/phase3/e8_remedies.jsonl").readline())
        return {"name": "E8 R3+R4+R5", "geometry": [PADERBORN_6203.n_balls, PADERBORN_6203.ball_diameter,
                                                    PADERBORN_6203.pitch_diameter, 0.0],
                "s_max": e8["slip"]["s_max"], "eps": e8["slip"]["eps"], "fixed_lines_hz": e8["fixed_lines_hz"],
                "calibration": "incumbent"}
    c = json.loads(Path(config).read_text())["p1"]
    return {"name": c["name"], "geometry": c["geometry"], "s_max": c["s_max"], "eps": c["eps"],
            "fixed_lines_hz": c["fixed_lines_hz"], "calibration": c["calibration_method"]}


def _ev(args):
    x, rpm, g, s, e = args
    return p1.tooth_evidence(x, rpm, {"e": (g, s, e)})["e"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="e8")
    ap.add_argument("--name", default="e10_matlab")
    a = ap.parse_args()
    lst = record_list()
    extract(lst["check"] + lst["calibration"])
    pl = pipeline(a.config)
    n, d, D, alpha = pl["geometry"]
    g = BearingGeometry("p1", int(n), d, D, alpha)
    M = {f"{m.condition}_{m.bearing}_{m.index}": m for m in P.load("dev")}
    stems = lst["calibration"] + lst["check"]
    with ProcessPoolExecutor(8) as ex:
        E = dict(zip(stems, ex.map(_ev, [(M[s].x, M[s].rpm, g, pl["s_max"], pl["eps"]) for s in stems], chunksize=4)))
    conds = list(P.split_config()["conditions"])
    cal = [M[s] for s in lst["calibration"]]
    cond_rpm = {c: float(np.mean([m.rpm for m in cal if m.condition == c])) for c in conds}
    gates = p1.gate_table(g, cond_rpm, pl["fixed_lines_hz"], pl["s_max"], pl["eps"])
    calib = {}
    for c in conds:
        ss = [s for s in lst["calibration"] if M[s].condition == c]
        C = p1.channels(np.stack([E[s] for s in ss]), np.stack([gates[c]] * len(ss)))
        calib[c] = p1.calibrate(C, np.array([M[s].bearing for s in ss]), pl["calibration"])
    params = {"pipeline": pl["name"], "fs": p1.FS, "orders": [g.fault_orders()[k] for k in DEFECTS],
              "geometry": pl["geometry"], "s_max": pl["s_max"], "eps": pl["eps"], "clip": [-3, 8],
              "calibration_method": pl["calibration"], "conditions": conds, "cond_rpm": [cond_rpm[c] for c in conds],
              "gates": [gates[c].astype(int).tolist() for c in conds],
              "mean": [calib[c].mu.tolist() for c in conds], "sd": [calib[c].sd.tolist() for c in conds],
              "threshold": [calib[c].thr for c in conds], "percentile": p1.PERCENTILE}
    if a.config != "e8":   # 4.2: what MATLAB receives must be the frozen pipeline's numbers
        fz = json.loads(Path(a.config).read_text())["p1"]
        assert all(fz["gates"][fz["geometry_key"]][c] == params["gates"][i] for i, c in enumerate(conds)), "gates"
        assert all(fz["gate_rpm"][c] == cond_rpm[c] for c in conds), "gate speeds"
        assert all(fz["calibration"][c]["threshold"] == calib[c].thr for c in conds), "thresholds"
    out = Path("results/phase3")
    (out / f"{a.name}_params.json").write_text(json.dumps(params, indent=1, default=lambda v: None if v != v else v))
    with open(out / f"{a.name}_python.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["record", "set", "bearing", "condition", "index", "rpm", "n"] +
                   [f"E_{d}_h{h}" for d in DEFECTS for h in (1, 2, 3)] + ["C_BPFI", "C_BPFO", "C_2BSF", "maxz", "pred"])
        for s in stems:
            m = M[s]
            ci = conds.index(m.condition)
            C = p1.channels(E[s][None], gates[m.condition][None])
            z = calib[m.condition].z(C)
            w.writerow([s, "calibration" if s in lst["calibration"] else "check", m.bearing, m.condition, m.index,
                        repr(m.rpm), len(m.x)] + [repr(float(v)) for v in E[s].ravel()] +
                       [repr(float(v)) for v in C[0]] + [repr(float(z.max())), int(calib[m.condition].predict(C)[0])])
    print(json.dumps({k: v for k, v in params.items() if k not in ("mean", "sd")}, indent=None))


if __name__ == "__main__":
    main()
