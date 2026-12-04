"""E10 / 4.1: freeze the final test configuration, configs/final_test_v1.json (dev split only).

Contents:
  * code_commit (git HEAD when frozen) and the sha256 of every source file the final run depends
    on and of every P2 model (text hashed with LF line endings);
  * P1, the variant adopted by the pre-set rule of Amendment 2 (results/phase3/e10_candidates.jsonl):
    geometry, s_max / eps, defect orders, the tooth windows (centre h o and edges
    [h o (1 - s_max) - D, h o (1 + eps) + D], D = 1 / (T f_r), T = 4 s, at each condition's gate
    speed), the fixed lines, gate speeds and gate tables, and mean / SD / threshold per condition,
    all recomputed here from K001-K003 measurements 1..12 with pdm.p1.fit (equal to E8's numbers
    for the incumbent: e10_p1_dev.md);
  * the secondary's recipe; P2 (LogReg_DAES, WDCNN seeds 0-2, ensemble only if C4 was adopted);
  * reporting rules and the dev reference the dry run must reproduce (e10_p1_dev.jsonl /
    e10_candidates.jsonl for P1; e9 CV and e10_close bootstrap for P2).

Usage:  python scripts/e10_freeze.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from final_test import sha_file                         # noqa: E402

from pdm import p1                                      # noqa: E402
from pdm.datasets import paderborn as P                 # noqa: E402

SOURCES = ["src/pdm/p1.py", "src/pdm/dsp/remedies.py", "src/pdm/dsp/daes.py", "src/pdm/dsp/envelope.py",
           "src/pdm/diagnosability.py", "src/pdm/bearing.py", "src/pdm/datasets/paderborn.py",
           "src/pdm/models/wdcnn.py", "src/pdm/models/train.py", "scripts/final_test.py", "scripts/e9_p2_dev_cv.py",
           "results/phase1/records.csv", "configs/paderborn_split.json", "configs/paderborn_p2_folds.json"]
MODELS = ["results/phase3/p2_models/logreg_daes.json"] + [f"results/phase3/p2_models/wdcnn_p2_seed{s}.pt" for s in (0, 1, 2)]


def norm(x):
    return json.loads(json.dumps(x, default=float))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dec = json.loads(open("results/phase3/e10_candidates.jsonl").readline())
    variant = dec["p1"]["adopted"]
    cand = {r["variant"]: r for r in map(json.loads, open("results/phase3/e10_candidates.jsonl")) if r["kind"] == "variant"}
    ref = next(r for r in map(json.loads, open("results/phase3/e10_p1_dev.jsonl")) if r.get("variant") == variant) \
        if variant == "incumbent" else cand[variant]
    assert all(ref[k] == cand[variant][k] for k in ("lohbo", "lohbo_c3", "commissioning")), "Part 2 and Part 3 disagree"
    e9 = json.loads(open("results/phase3/e9_p2_dev_cv.jsonl").readline())
    model_sha = {p: sha_file(p) for p in MODELS}
    import hashlib
    for p in MODELS:   # the models are the ones E9 wrote (E9 hashed raw bytes)
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == e9["model_sha256"][Path(p).name], p
    geoms = p1.geometries()
    key = p1.VARIANTS[variant][0]
    g, s, e = geoms[key]
    hb = ["K001", "K002", "K003"]
    M = P.load("dev", bearings_only=hb, side=("speed",))
    M = [m for m in M if m.index <= p1.N_CAL]
    D = p1.build(M, geoms)
    cal = np.arange(len(M))
    m = p1.model_dict(p1.fit(D, cal, variant, geoms, {}))
    o = g.fault_orders()
    orders = {"BPFI": o["BPFI"], "BPFO": o["BPFO"], "2BSF": 2 * o["BSF"]}
    windows = {}
    for c, rpm in m["gate_rpm"].items():
        fr = rpm / 60
        dlt = 1 / (4.0 * fr)
        windows[c] = {d: [{"h": h, "centre_order": h * v, "lo_order": h * v * (1 - s) - dlt, "hi_order": h * v * (1 + e) + dlt,
                           "centre_hz": h * v * fr, "lo_hz": (h * v * (1 - s) - dlt) * fr, "hi_hz": (h * v * (1 + e) + dlt) * fr}
                          for h in (1, 2, 3)] for d, v in orders.items()}
    close = json.loads(open("results/phase3/e10_close.jsonl").readline())
    cfg = {
        "name": "final_test_v1", "frozen_on": str(date.today()), "code_commit": head,
        "note": "Frozen under Amendment 2 (results/phase3/NOTES.md). Run once: PDM_UNLOCK_TEST=1 python scripts/final_test.py, "
                "only on the project owner's explicit instruction.",
        "source_sha256": {p: sha_file(p) for p in SOURCES}, "model_sha256": model_sha,
        "calibration_bearings": hb, "test_healthy_bearings": ["K004", "K005", "K006"],
        "p1": {"name": f"P1 {variant} (R3 + R4 + R5{'' if variant == 'incumbent' else ', ' + variant})", "variant": variant,
               "calibration_method": p1.VARIANTS[variant][1],
               "geometry": [g.n_balls, g.ball_diameter, g.pitch_diameter, g.contact_angle_deg], "geometry_key": key,
               "s_max": s, "eps": e, "orders": orders, "T_gate_s": 4.0, "tooth_windows": windows,
               **{k: m[k] for k in ("fixed_lines_hz", "gate_rpm", "gates", "calibration")},
               "calibration_records": "K001-K003 measurements 1..12 (144 records), per condition",
               "decision": "max z > threshold of the record's condition -> 1 + argmax z (1 inner, 2 outer, 3 ball), else healthy"},
        "p1_secondary": {"label": "uses the knowledge that K004-K006 are healthy",
                         "recipe": "per-condition mean, population SD + 1e-6 and 99th percentile (numpy linear) of the "
                                   f"{p1.VARIANTS[variant][1]} max z, recomputed with pdm.p1.calibrate_conditions on "
                                   "K004-K006 measurements 1..12; fixed lines, gate speeds, gate tables, geometry and "
                                   "s_max / eps stay frozen; evaluated on K004-K006 measurements 13..20 and all faulty "
                                   "test records; always reported after the primary"},
        "p2": {"logreg": {"file": MODELS[0], "features": 18, "rule": "argmax of standardised features x coef + intercept"},
               "wdcnn": {"seeds": [0, 1, 2], "files": MODELS[1:], "input_fs_hz": 64000, "resample_poly": [3, 16],
                         "fs_hz": 12000, "window": 2048, "record_rule": "majority vote of non-overlapping windows"},
               "ensemble": ({"rule": "0.5 LogReg proba + 0.5 seed-averaged WDCNN record proba"} if dec["c4"]["adopted"] else None)},
        "reporting": {"headline": "P1 primary, per-record 3-class balanced accuracy",
                      "metrics": ["balanced accuracy (mean over classes of mean per-bearing accuracy)", "recall per class",
                                  "recall per condition", "accuracy per bearing", "confusion matrices",
                                  "95 % bearing-bootstrap interval, 20 000 resamples, seed 0, bearings resampled within class",
                                  "C3: groups of 5 consecutive measurements (primary only)"],
                      "ball": "not diagnosable on the 6203 (2BSF gated at every condition); never a true class; counted wrong if predicted",
                      "order": ["P1 primary", "P1 primary C3", "P1 secondary", "P2 LogReg_DAES", "P2 WDCNN per seed / pooled"]},
        "dev_reference": {"p1": {k: norm(ref[k]) for k in ("lohbo", "lohbo_c3", "commissioning")},
                          "p2_cv_mean": dec["c4"]["cv_mean"], "p2_bootstrap": close["bootstrap"],
                          "adoption": dec["p1"], "c4": {k: dec["c4"][k] for k in ("cv_mean", "best_single", "adopted")}},
    }
    Path("configs/final_test_v1.json").write_text(json.dumps(cfg, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"frozen: variant {variant}, {len(m['fixed_lines_hz'])} lines, thresholds "
          + ", ".join(f"{c} {v['threshold']:.5f}" for c, v in m["calibration"].items()) + f"; code commit {head[:7]}")


if __name__ == "__main__":
    main()
