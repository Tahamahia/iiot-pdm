"""E10 / 1.6: the review's checks, reproduced in repo code (dev split only, no new experiment).

1. Nested selection over the 128 E8 variants with E8's pre-set rule (fewest remedies within 1 pp of
   the best balanced accuracy; ties: higher accuracy), so that the variant scored on a bearing was
   never selected on that bearing:
   * leave-one-bearing-out (14 outer folds): select on the other 13 bearings, score the held-out one;
   * the P2 3-fold split (configs/paderborn_p2_folds.json): select on two folds, score the third.
   Inner-set balanced accuracy = mean over classes of the mean per-bearing accuracy (every healthy
   bearing has 32 evaluation records and every faulty one 80, so this equals the pooled recall).
   The outer score pools the held-out bearings the same way. Calibration is E8's (K001-K003
   measurements 1-12) in every fold: only the selection is nested. Computed from the per-bearing
   accuracies in e8_remedies.jsonl, for the committed E8 run before the E10 / 1.4 fix (git
   5aa10a8) and for the corrected run.
2. Bearing bootstrap, 95 % percentile intervals: 20 000 resamples, numpy default_rng(0); in each
   resample the bearings of each class are drawn with replacement (as many as the class has) and
   the balanced accuracy is the mean over classes of the mean per-bearing accuracy. For P1 (E8,
   R3 + R4 + R5), P2 LogReg_DAES (held-out bearings) and P2 WDCNN (per-bearing accuracy averaged
   over seeds 0-2, held-out bearings), from e8_remedies.jsonl and e10_p2_records.jsonl.
3. Effective contact angle (pdm.p1.alpha_eff, angle_from_offset): CWRU drive-end Phase 1 offsets
   of correctly diagnosed records, the angle that explains the median outer- and inner-race
   offsets, and the BPFO shift it predicts on the Paderborn 6203 (D = 28.55 mm); against KA01's
   measured BPFO offset (e8_remedies.jsonl). Also the shift implied by the documented pitch
   diameter 29.05 mm (e10_bearing_metadata.md) at contact angle 0.

Output: results/phase3/e10_close.md, e10_close.jsonl.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from pdm import p1
from pdm.bearing import PADERBORN_6203, BearingGeometry

OUT = Path("results/phase3")
CLS = {0: "healthy", 1: "inner", 2: "outer"}


def label(b):
    return 0 if b.startswith("K0") else (1 if b.startswith("KI") else 2)


def bal(acc: dict, bearings) -> float:
    return float(np.mean([np.mean([acc[b] for b in bearings if label(b) == c]) for c in range(3)]))


def select(rows, bearings):
    sc = [(bal(r["per_bearing"], bearings), r) for r in rows]
    best = max(s for s, _ in sc)
    near = [(s, r) for s, r in sc if s >= best - 0.01]
    return min(near, key=lambda t: (t[1]["n_remedies"], -t[0]))[1]


def nested(rows):
    bs = sorted(rows[0]["per_bearing"])
    lobo, chosen = {}, []
    for b in bs:
        r = select(rows, [x for x in bs if x != b])
        lobo[b] = r["per_bearing"][b]; chosen.append(r["variant"])
    folds = json.loads(Path("configs/paderborn_p2_folds.json").read_text())["folds"]
    fb = [[b for cls in f.values() for b in cls] for f in folds]
    f3, chosen3, per_fold = {}, [], []
    for k, held in enumerate(fb):
        r = select(rows, [b for b in bs if b not in held])
        for b in held:
            f3[b] = r["per_bearing"][b]
        chosen3.append(r["variant"]); per_fold.append(bal(r["per_bearing"], held))
    return {"lobo_balanced_acc": bal(lobo, bs), "lobo_chosen": {v: chosen.count(v) for v in set(chosen)},
            "fold3_balanced_acc_pooled": bal(f3, bs), "fold3_balanced_acc_mean_of_folds": float(np.mean(per_fold)),
            "fold3_per_fold": per_fold, "fold3_chosen": chosen3,
            "full_selection": select(rows, bs)["variant"], "full_balanced_acc": bal(select(rows, bs)["per_bearing"], bs)}


def bootstrap(acc: dict, n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    by = {c: np.array([acc[b] for b in sorted(acc) if label(b) == c]) for c in range(3)}
    draws = np.mean([by[c][rng.integers(0, len(by[c]), (n, len(by[c])))].mean(1) for c in range(3)], 0)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"point": bal(acc, sorted(acc)), "lo": float(lo), "hi": float(hi), "n_resamples": n, "seed": seed,
            "bearings_per_class": [len(by[c]) for c in range(3)]}


def variants(text):
    return [json.loads(l) for l in text.splitlines() if l.strip() and json.loads(l)["kind"] == "variant"]


def main():
    before = variants(subprocess.run(["git", "show", "5aa10a8:results/phase3/e8_remedies.jsonl"], capture_output=True,
                                     text=True, encoding="utf-8", check=True).stdout)
    after = variants((OUT / "e8_remedies.jsonl").read_text(encoding="utf-8"))
    res = {"nested_before_fix": nested(before), "nested_after_fix": nested(after)}
    inc = next(r for r in after if r["variant"] == "R3 + R4 + R5")
    rec = [json.loads(l) for l in open(OUT / "e10_p2_records.jsonl") if '"kind": "record"' in l]
    pb = {}
    for r in rec:
        key = "LogReg_DAES" if r["model"] == "LogReg_DAES" else "WDCNN"
        pb.setdefault(key, {}).setdefault(r["bearing"], []).append(r["pred"] == r["label"])
    acc = {m: {b: float(np.mean(v)) for b, v in d.items()} for m, d in pb.items()}   # WDCNN: pooled over seeds
    res["bootstrap"] = {"P1 E8 R3+R4+R5 (dev, E8 protocol)": bootstrap(inc["per_bearing"]),
                        "P2 LogReg_DAES (held-out bearings)": bootstrap(acc["LogReg_DAES"]),
                        "P2 WDCNN, seeds 0-2 pooled (held-out bearings)": bootstrap(acc["WDCNN"])}
    a = p1.alpha_eff()
    g0 = PADERBORN_6203.fault_orders()
    pred = {k: 100 * (p1.with_angle(PADERBORN_6203, a[f"alpha_{k}_deg"]).fault_orders()["BPFO"] / g0["BPFO"] - 1)
            for k in ("OR", "IR")}
    pred["eff"] = 100 * (p1.with_angle(PADERBORN_6203, a["alpha_eff_deg"]).fault_orders()["BPFO"] / g0["BPFO"] - 1)
    doc = BearingGeometry("doc", 8, 6.75, 29.05).fault_orders()
    setup = json.loads(open(OUT / "e8_remedies.jsonl").readline())
    ka01 = setup["KA01_peak_offsets_pct"]
    res["contact_angle"] = {**a, "pred_bpfo_shift_pct": pred, "KA01_bpfo_offset_pct": ka01,
                            "documented_D_29_05": {k: 100 * (doc[k] / g0[k] - 1) for k in ("BPFO", "BPFI", "2BSF")},
                            "KA01_vs_documented_pct": {h: 100 * ((1 + ka01[f"BPFO_h{h}_offset_pct"]["median"] / 100)
                                                                 * g0["BPFO"] / doc["BPFO"] - 1) for h in (1, 2, 3)}}
    (OUT / "e10_close.jsonl").write_text(json.dumps(res) + "\n", encoding="utf-8")
    write_md(res)
    print((OUT / "e10_close.md").read_text(encoding="utf-8"))


def write_md(r):
    L = ["# E10 / 1.6: the review's checks reproduced in repo code (dev split only)", "",
         "Generated by `scripts/e10_close.py` from `e10_close.jsonl`.", "",
         "## 1. Nested selection over the 128 E8 variants (pre-set rule)", "",
         "| E8 run | full-dev selection (balanced acc.) | leave-one-bearing-out: balanced acc., variants chosen | "
         "P2 3-fold: balanced acc. pooled / mean of folds | P2 3-fold: variant chosen per fold |", "|---|---|---|---|---|"]
    for tag, key in (("committed (5aa10a8, before the R1b fix)", "nested_before_fix"), ("after the R1b fix (1.4)", "nested_after_fix")):
        n = r[key]
        L.append(f"| {tag} | {n['full_selection']} ({100 * n['full_balanced_acc']:.1f} %) | "
                 f"{100 * n['lobo_balanced_acc']:.1f} %; " + ", ".join(f"{v} {c}/14" for v, c in n["lobo_chosen"].items())
                 + f" | {100 * n['fold3_balanced_acc_pooled']:.1f} % / {100 * n['fold3_balanced_acc_mean_of_folds']:.1f} % | "
                 + "; ".join(n["fold3_chosen"]) + " |")
    L += ["", "Calibration is E8's in every fold; only the choice among the 128 variants is nested.", "",
          "## 2. Bearing bootstrap, 95 % intervals (20 000 resamples, seed 0, bearings resampled within class)", "",
          "| Model | bearings H / I / O | balanced acc. (%) | 95 % interval (%) |", "|---|---|---|---|"]
    for m, b in r["bootstrap"].items():
        L.append(f"| {m} | {' / '.join(map(str, b['bearings_per_class']))} | {100 * b['point']:.1f} | "
                 f"[{100 * b['lo']:.1f}, {100 * b['hi']:.1f}] |")
    L += ["", "The review quoted P1 62.0 [50.2, 75.8], LogReg 67.5 [45.9, 85.1], WDCNN pooled 63.6 [40.5, 83.7]. The "
          "point values are identical; the interval ends differ by at most 0.2 pp, which is Monte Carlo error from a "
          "different order of random draws (same seed, different resampling code)."]
    c = r["contact_angle"]
    k = c["KA01_bpfo_offset_pct"]
    L += ["", "## 3. Effective contact angle (CWRU drive end only) and the Paderborn BPFO", "",
          "| Quantity | value |", "|---|---|",
          f"| CWRU DE outer race: median offset (n) | {c['median_OR_pct']:+.2f} % ({c['n_OR']}) → angle {c['alpha_OR_deg']:.2f}° |",
          f"| CWRU DE inner race: median offset (n) | {c['median_IR_pct']:+.2f} % ({c['n_IR']}) → angle {c['alpha_IR_deg']:.2f}° |",
          f"| α_eff (mean of the two) | {c['alpha_eff_deg']:.2f}° |",
          f"| predicted Paderborn BPFO shift (D = 28.55 mm) | {c['pred_bpfo_shift_pct']['OR']:+.2f} % (OR angle) .. "
          f"{c['pred_bpfo_shift_pct']['IR']:+.2f} % (IR angle); α_eff {c['pred_bpfo_shift_pct']['eff']:+.2f} % |",
          f"| KA01 measured BPFO offset vs D = 28.55 mm, h = 1 / 2 / 3 (median) | "
          + " / ".join(f"{k[f'BPFO_h{h}_offset_pct']['median']:+.2f} %" for h in (1, 2, 3)) + " |",
          f"| documented D = 29.05 mm, contact angle 0: BPFO / BPFI / 2BSF shift vs 28.55 mm | "
          + " / ".join(f"{c['documented_D_29_05'][q]:+.2f} %" for q in ("BPFO", "BPFI", "2BSF")) + " |",
          f"| KA01 measured BPFO offset vs D = 29.05 mm, h = 1 / 2 / 3 | "
          + " / ".join(f"{c['KA01_vs_documented_pct'][h]:+.2f} %" for h in (1, 2, 3)) + " |", "",
          "Two explanations fit KA01's peak: a load-induced contact angle of about 8.5° (estimated on CWRU only) with "
          "D = 28.55 mm puts BPFO where KA01 measures it; the documented D = 29.05 mm at contact angle 0 puts BPFO "
          "above it, so KA01 would then sit below the kinematic value, as rolling-element slip predicts. One "
          "artificially damaged outer-race bearing cannot separate the two; both are fixed as candidates (C2, C5) in "
          "Amendment 2 before any Part 2–3 number."]
    (OUT / "e10_close.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
