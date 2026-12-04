"""E10 / Part 3: the candidates of Amendment 2, dev split only, and the pre-set adoption rule.

P1 candidates (pdm.p1.VARIANTS), each scored under LOHBO (primary analogue) and the commissioning
analogue (E8 protocol), with C3 group decisions, by scripts/e10_p1_dev.run_variant:
  C1      cross-bearing (out-of-bearing) threshold, nested in each LOHBO fold
  C2      tooth centres at the CWRU contact angle alpha_eff, slip window re-estimated
  C5      documented pitch diameter (29.05 mm IBU / MTK, 28.55 mm FAG), contact angle 0
  C1 + C2, C1 + C5
Adoption (Amendment 2, fixed before this run): a candidate replaces the incumbent only if its LOHBO
balanced accuracy is higher by more than 1 pp, or its held-out healthy recall is higher by at least
5 pp while its balanced accuracy is at most 1 pp lower; among several, the highest balanced
accuracy, then (within 0.1 pp) the fewest changes.

C4 (P2 ensemble): per held-out record, the equal-weight mean of the LogReg_DAES class probabilities
and the WDCNN record probability (mean window softmax, averaged over seeds 0-2), argmax; per-fold
balanced accuracy with E9's function (scripts/e9_p2_dev_cv.balanced_acc), CV mean over the 3 folds,
from results/phase3/e10_p2_records.jsonl. Adopted only if the CV mean beats the better single P2
model (CV mean: LogReg_DAES, or WDCNN averaged over seeds) by more than 1 pp.

Output: results/phase3/e10_candidates.md, e10_candidates.jsonl.

Usage:  python scripts/e10_candidates.py [--jobs 8]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e9_p2_dev_cv import balanced_acc                     # noqa: E402
from e10_p1_dev import load, run_variant, variant_tables  # noqa: E402

from pdm import p1                                        # noqa: E402

CHANGES = {"incumbent": 0, "C1": 1, "C2": 1, "C5": 1, "C1 + C2": 2, "C1 + C5": 2}


def adopt(res: dict) -> dict:
    inc = res["incumbent"]["lohbo"]
    b0, h0 = inc["balanced_acc"], inc["recall"][0]
    rows, ok = [], []
    for v, r in res.items():
        if v == "incumbent":
            continue
        b, h = r["lohbo"]["balanced_acc"], r["lohbo"]["recall"][0]
        rule_a = b - b0 > 0.01
        rule_b = h - h0 >= 0.05 and b0 - b <= 0.01
        rows.append({"variant": v, "d_balanced_pp": 100 * (b - b0), "d_healthy_pp": 100 * (h - h0),
                     "rule_balanced": rule_a, "rule_healthy": rule_b, "qualifies": rule_a or rule_b})
        if rule_a or rule_b:
            ok.append((b, v))
    chosen = "incumbent"
    if ok:
        best = max(b for b, _ in ok)
        chosen = min((v for b, v in ok if b >= best - 0.001), key=lambda v: (CHANGES[v], -res[v]["lohbo"]["balanced_acc"]))
    return {"rows": rows, "adopted": chosen}


def c4():
    rec = [json.loads(l) for l in open("results/phase3/e10_p2_records.jsonl") if '"kind": "record"' in l]
    lr, wd = {}, {}
    for r in rec:
        k = (r["fold"], r["bearing"], r["condition"], r["index"])
        if r["model"] == "LogReg_DAES":
            lr[k] = (r["label"], np.array(r["proba"]))
        else:
            wd.setdefault(k, {})[r["seed"]] = (np.array(r["proba"]), r["pred"])
    assert set(lr) == set(wd) and all(len(v) == 3 for v in wd.values())
    out = {"per_fold": {}}
    for f in sorted({k[0] for k in lr}):
        ks = sorted(k for k in lr if k[0] == f)
        y = np.array([lr[k][0] for k in ks])
        p_lr = np.stack([lr[k][1] for k in ks])
        p_wd = np.stack([np.mean([wd[k][s][0] for s in (0, 1, 2)], 0) for k in ks])
        ens = 0.5 * p_lr + 0.5 * p_wd
        out["per_fold"][f] = {
            "LogReg_DAES": balanced_acc(y, p_lr.argmax(1))[0],
            "WDCNN (mean over seeds of the per-seed score)": float(np.mean([balanced_acc(y, np.array([wd[k][s][1] for k in ks]))[0]
                                                                         for s in (0, 1, 2)])),
            "WDCNN seed-averaged probability": balanced_acc(y, p_wd.argmax(1))[0],
            "C4 ensemble": balanced_acc(y, ens.argmax(1))[0], "n": len(ks)}
    models = list(next(iter(out["per_fold"].values())).keys())[:-1]
    out["cv_mean"] = {m: float(np.mean([v[m] for v in out["per_fold"].values()])) for m in models}
    out["cv_sd"] = {m: float(np.std([v[m] for v in out["per_fold"].values()])) for m in models}
    best_single = max(out["cv_mean"]["LogReg_DAES"], out["cv_mean"]["WDCNN (mean over seeds of the per-seed score)"])
    out["best_single"] = best_single
    out["adopted"] = out["cv_mean"]["C4 ensemble"] - best_single > 0.01
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/paderborn")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    D, geoms, pitch, _ = load(a.data, a.jobs)
    res = {v: run_variant(D, geoms, pitch, v) for v in p1.VARIANTS}
    dec = adopt(res)
    e4 = c4()
    out = Path("results/phase3")
    with open(out / "e10_candidates.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"kind": "decision", "p1": dec, "c4": e4, "runtime_s": time.time() - t0}, default=float) + "\n")
        for r in res.values():
            f.write(json.dumps({"kind": "variant", **{k: v for k, v in r.items() if k != "_sec"}}, default=float) + "\n")
    g = {k: (gg.pitch_diameter, gg.contact_angle_deg, gg.fault_orders(), s, e) for k, (gg, s, e) in geoms.items()}
    L = ["# E10 / Part 3: candidates of Amendment 2 (dev split only)", "",
         f"Generated by `scripts/e10_candidates.py` from `e10_candidates.jsonl`; runtime {(time.time() - t0) / 60:.1f} min. "
         "Rule, candidates and adoption criteria were fixed in Amendment 2 (`NOTES.md`) before this run.", "",
         "Tooth-centre models:", "", "| Key | pitch diameter (mm) | contact angle (deg) | BPFI / BPFO / 2BSF (orders) | s_max | ε |",
         "|---|---|---|---|---|---|"]
    for k, (d, al, o, s, e) in g.items():
        L.append(f"| {k} | {d} | {al:.2f} | {o['BPFI']:.4f} / {o['BPFO']:.4f} / {2 * o['BSF']:.4f} | {s:.6f} | {e:.6f} |")
    L += ["", "## P1 candidates: summary (LOHBO = primary analogue)", "",
          "| Variant | LOHBO balanced acc. [95 %] | Δ vs incumbent (pp) | healthy recall (K001 / K002 / K003) | Δ healthy (pp) | "
          "inner | outer | C3 groups | commissioning analogue (E8 protocol) | qualifies |", "|---|---|---|---|---|---|---|---|---|---|"]
    b0 = res["incumbent"]["lohbo"]
    rr = {r["variant"]: r for r in dec["rows"]}
    for v, r in res.items():
        lo = r["lohbo"]
        bb = lo["bootstrap"]
        pb = lo["per_bearing"]
        d = rr.get(v)
        L.append(f"| {v} | {100 * lo['balanced_acc']:.1f} [{100 * bb['lo']:.1f}, {100 * bb['hi']:.1f}] | "
                 f"{'' if d is None else format(d['d_balanced_pp'], '+.1f')} | "
                 f"{100 * lo['recall'][0]:.1f} ({100 * pb['K001']:.1f} / {100 * pb['K002']:.1f} / {100 * pb['K003']:.1f}) | "
                 f"{'' if d is None else format(d['d_healthy_pp'], '+.1f')} | {100 * lo['recall'][1]:.1f} | {100 * lo['recall'][2]:.1f} | "
                 f"{100 * r['lohbo_c3']['balanced_acc']:.1f} | {100 * r['commissioning']['balanced_acc']:.1f} | "
                 f"{'' if d is None else ('**yes**' if d['qualifies'] else 'no')} |")
    L += ["", f"**Decision (pre-set rule): {dec['adopted']}.** " + (
        "No candidate meets either criterion, so the incumbent R3 + R4 + R5 stays." if dec["adopted"] == "incumbent" else
        f"{dec['adopted']} meets the criterion and replaces the incumbent in the frozen configuration."), "",
          "## C4: P2 ensemble (bearing-grouped 3-fold CV, held-out records)", "",
          "| Model | fold 0 | fold 1 | fold 2 | CV mean ± SD |", "|---|---|---|---|---|"]
    for m in e4["cv_mean"]:
        L.append(f"| {m} | " + " | ".join(f"{100 * e4['per_fold'][f][m]:.1f}" for f in sorted(e4["per_fold"]))
                 + f" | {100 * e4['cv_mean'][m]:.1f} ± {100 * e4['cv_sd'][m]:.1f} |")
    L += ["", f"Better single model (CV mean): {100 * e4['best_single']:.1f} %. **C4 "
          + ("adopted" if e4["adopted"] else "not adopted") + f"** (needs > {100 * e4['best_single'] + 1:.1f} %).", "",
          "SD here is over the 3 fold means; E9 reports WDCNN 61.4 ± 2.9 with the SD over the 9 seed × fold runs. "
          "The C1 / C2 / C5 healthy-recall gains come with larger losses in inner- and outer-race recall (table above).", "",
          "## Details per variant", ""]
    for r in res.values():
        L += variant_tables(r)
    (out / "e10_candidates.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
