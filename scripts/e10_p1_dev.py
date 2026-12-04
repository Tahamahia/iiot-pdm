"""E10 / 2.2: the honest dev reference of P1 (Amendment 2), dev split only.

Primary protocol, leave one healthy bearing out (LOHBO): for each healthy dev bearing h
(K001, K002, K003) the census lines, gate speeds, gate tables and per-condition calibration are
computed from the other two healthy bearings' measurements 1..12 only (pdm.p1.fit); bearing h is
evaluated on all 20 measurements and every faulty dev bearing on all 20 measurements in every fold.
A faulty bearing's accuracy is its mean over the 3 folds; recall per class = mean per-bearing
accuracy of the class; balanced accuracy = mean of the three recalls; 95 % bearing-bootstrap
interval (20 000 resamples, seed 0). C3 (groups of 5 consecutive measurements, median max z) is
reported for this protocol.

Secondary analogue (per-bearing commissioning; on dev = E8's protocol): calibrate on K001-K003
measurements 1..12, evaluate measurements 13..20 and all faulty records. For the incumbent this
must reproduce E8's R3 + R4 + R5 exactly (per-bearing accuracies, the 27 lines, the thresholds):
checked below.

Output: results/phase3/<name>.md, <name>.jsonl (default name e10_p1_dev).

Usage:  python scripts/e10_p1_dev.py [--variants incumbent] [--name e10_p1_dev] [--jobs 8]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from pdm import p1
from pdm.datasets import paderborn as P

CLS = ["healthy", "inner", "outer"]


def load(data="data/paderborn", jobs=8):
    t0 = time.time()
    M = P.load("dev", root=data, side=("speed",))                       # never "test"
    geoms = p1.geometries()
    D = p1.build(M, geoms, jobs)
    del M
    return D, geoms, p1.pitch_table(), time.time() - t0


def e8_check(sec: dict) -> dict:
    """The incumbent's commissioning run on dev must equal E8's R3 + R4 + R5."""
    e8 = [json.loads(l) for l in open("results/phase3/e8_remedies.jsonl", encoding="utf-8")]
    setup = e8[0]
    var = next(r for r in e8 if r.get("kind") == "variant" and r["variant"] == "R3 + R4 + R5")
    sc = p1.score(sec["rows"])
    m = sec["model"]
    thr_e8 = var["thresholds"]
    out = {"lines_equal": [round(x, 2) for x in m["fixed_lines_hz"]] == [round(x, 2) for x in setup["fixed_lines_hz"]],
           "n_lines": len(m["fixed_lines_hz"]),
           "max_abs_diff_per_bearing": max(abs(sc["per_bearing"][b] - var["per_bearing"][b]) for b in var["per_bearing"]),
           "balanced_acc": sc["balanced_acc"], "e8_balanced_acc": var["balanced_acc_3"],
           "gate_rpm_max_abs_diff": max(abs(m["gate_rpm"][c] - setup["calibration_rpm"][c]) for c in m["gate_rpm"])}
    out["max_abs_diff_threshold"] = max(abs(m["calibration"][c]["threshold"] - thr_e8[c]) for c in thr_e8)
    return out


def run_variant(D, geoms, pitch, v):
    lo = p1.lohbo(D, v, geoms, pitch)
    sec = p1.commissioning(D, v, geoms, pitch)
    return {"variant": v, "lohbo": p1.score(lo["rows"]), "lohbo_c3": p1.score(lo["groups"]),
            "lohbo_folds": lo["folds"], "commissioning": p1.score(sec["rows"]), "commissioning_model": sec["model"],
            "_sec": sec}


def fmt_score(name, s):
    r = s["recall"]
    b = s["bootstrap"]
    return (f"| {name} | **{100 * s['balanced_acc']:.1f}** [{100 * b['lo']:.1f}, {100 * b['hi']:.1f}] | "
            f"{100 * r[0]:.1f} | {100 * r[1]:.1f} | {100 * r[2]:.1f} |")


def variant_tables(res) -> list[str]:
    v, lo = res["variant"], res["lohbo"]
    L = [f"### {v}", "", "| Protocol | balanced acc. [95 % bearing bootstrap] | healthy | inner | outer |", "|---|---|---|---|---|",
         fmt_score("LOHBO (primary analogue), per record", lo), fmt_score("LOHBO, C3 groups of 5 (secondary metric)", res["lohbo_c3"]),
         fmt_score("commissioning analogue (E8 protocol)", res["commissioning"]), "",
         "Held-out healthy recall per bearing (LOHBO): " + ", ".join(
             f"{b} {100 * lo['per_bearing'][b]:.1f} %" for b in ("K001", "K002", "K003")) + ".", "",
         "| Condition (LOHBO) | healthy | inner | outer | balanced |", "|---|---|---|---|---|"]
    for c, d in lo["per_condition"].items():
        L.append(f"| {c} | {100 * d[0]:.1f} | {100 * d[1]:.1f} | {100 * d[2]:.1f} | {100 * d['balanced']:.1f} |")
    L += ["", "| Bearing | class | LOHBO acc. (%) | commissioning acc. (%) |", "|---|---|---|---|"]
    for b in sorted(lo["per_bearing"], key=lambda b: (p1.class_of(b), b)):
        cm = res["commissioning"]["per_bearing"].get(b)
        L.append(f"| {b} | {CLS[p1.class_of(b)]} | {100 * lo['per_bearing'][b]:.1f} | "
                 + (f"{100 * cm:.1f}" if cm is not None else "") + " |")
    L += ["", "Confusion (LOHBO, rows = true healthy / inner / outer, columns = predicted healthy / inner / outer / ball; "
          "a faulty record counts 1/3 per fold):", "", "| true \\ pred | H | I | O | B |", "|---|---|---|---|---|"]
    for k, row in enumerate(lo["confusion"]):
        L.append(f"| {CLS[k]} | " + " | ".join(f"{x:.0f}" for x in row) + " |")
    L += ["", "| LOHBO fold (held out) | fixed lines | gate rpm (N15_M07_F10 / N09 / M01 / F04) | thresholds | "
          "separable teeth BPFI / BPFO / 2BSF at 1500 rpm; 900 rpm |", "|---|---|---|---|---|"]
    for f in res["lohbo_folds"]:
        m = f["model"]
        cs = list(m["calibration"])
        gk = next(iter(m["gates"]))
        g = m["gates"][gk]
        gs = lambda c: "/".join("".join("Y" if t else "n" for t in row) for row in g[c])
        L.append(f"| {f['held_out']} | {len(m['fixed_lines_hz'])} | " + " / ".join(f"{m['gate_rpm'][c]:.1f}" for c in
                 ("N15_M07_F10", "N09_M07_F10", "N15_M01_F10", "N15_M07_F04")) + " | "
                 + ", ".join(f"{c} {m['calibration'][c]['threshold']:.3f}" for c in cs)
                 + f" | {gs('N15_M07_F10')}; {gs('N09_M07_F10')} ({gk}) |")
    return L + [""]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/paderborn")
    ap.add_argument("--variants", nargs="+", default=["incumbent"])
    ap.add_argument("--name", default="e10_p1_dev")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    D, geoms, pitch, t_load = load(a.data, a.jobs)
    print(f"features of {len(D['label'])} records: {t_load:.0f} s", flush=True)
    res = [run_variant(D, geoms, pitch, v) for v in a.variants]
    inc = next((r for r in res if r["variant"] == "incumbent"), None)
    chk = e8_check(inc["_sec"]) if inc else None
    setup = {"kind": "setup", "geometries": {k: {"pitch_mm": g.pitch_diameter, "alpha_deg": g.contact_angle_deg,
                                                  "orders": g.fault_orders(), "s_max": s, "eps": e}
                                              for k, (g, s, e) in geoms.items()},
             "e8_check": chk, "runtime_s": time.time() - t0}
    out = Path("results/phase3")
    with open(out / f"{a.name}.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps(setup, default=float) + "\n")
        for r in res:
            f.write(json.dumps({"kind": "variant", **{k: v for k, v in r.items() if k != "_sec"}}, default=float) + "\n")
    L = [f"# E10 / 2.2: P1 dev reference under Amendment 2 ({', '.join(a.variants)})", "",
         f"Generated by `scripts/e10_p1_dev.py` from `{a.name}.jsonl`. Dev split only; runtime "
         f"{setup['runtime_s'] / 60:.1f} min.", ""]
    if chk:
        L += ["**Check against E8.** The incumbent's commissioning analogue (calibrate on K001–K003 measurements 1–12, "
              "evaluate 13–20 and all faulty records) is E8's protocol: "
              f"{chk['n_lines']} fixed lines (equal to E8's: {chk['lines_equal']}), gate speeds within "
              f"{chk['gate_rpm_max_abs_diff']:.2g} rpm, thresholds within {chk.get('max_abs_diff_threshold', float('nan')):.2g}, "
              f"per-bearing accuracies within {chk['max_abs_diff_per_bearing']:.2g}; balanced accuracy "
              f"{100 * chk['balanced_acc']:.1f} % (E8 {100 * chk['e8_balanced_acc']:.1f} %).", ""]
    for r in res:
        L += variant_tables(r)
    (out / f"{a.name}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
