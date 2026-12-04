"""Cross-implementation check: compare every metric of results/repro/summary.md between two runs.

Reads the raw JSON-lines files of a reference run (default results/repro, JAX backend) and of a
second run (default results/repro_torch, PyTorch backend), recomputes each summary metric for both,
and writes a Markdown table with the reference value, the second value and their difference.

Flag rule. A metric is flagged when |difference| > max(2 percentage points, 2 x seed SD).
"Seed SD" is the standard deviation across seeds (population SD, as in summary.md) of the
per-seed value of that metric; for metrics averaged over train->test pairs (E2, E4) the per-seed
value is first averaged over the pairs, so the SD measures seed-to-seed variation only, not the
spread between pairs. The larger of the two runs' seed SDs is used. Deterministic metrics
(physics rule) have seed SD 0, so only the 2-point floor applies.

Usage:  python scripts/compare_backends.py [--ref results/repro ...] [--new results/repro_torch ...]
"""
from __future__ import annotations

import argparse
import sys
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CLS = ["Healthy", "Inner", "Outer", "Ball"]
SNRS = [-4, -2, 0, 2, 4, 6, 8, 10]


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path)] if path.exists() else []


def metrics(dirs: list[Path]) -> dict[str, dict[int, float]]:
    """metric name -> {seed: value in %}. Seed -1 marks a deterministic (seed-free) metric.
    Several directories are pooled (e.g. seeds 0-2 in one run and seeds 3-7 in another)."""
    R = [r for d in dirs for r in load(d / "results.jsonl")]
    E4 = [r for d in dirs for r in load(d / "e4.jsonl")]
    E5 = [r for d in dirs for r in load(d / "e5.jsonl")]
    per = defaultdict(lambda: defaultdict(list))  # metric -> seed -> list of values to average
    for r in R:
        s = r["seed"]
        if r["exp"] == "E1":
            per["E1 same domain"][s].append(100 * r["acc"])
        elif r["exp"] == "E3":
            per[f"E3 SNR {r['snr_db']:+d} dB"][s].append(100 * r["acc"])
        elif r["exp"] == "E2":
            per["E2 cross-load, WDCNN"][s].append(100 * r["acc"])
            per["E2 cross-load, WDCNN + AdaBN"][s].append(100 * r["acc_adabn"])
            per[f"E2 {r['pair']} WDCNN"][s].append(100 * r["acc"])
            per[f"E2 {r['pair']} + AdaBN"][s].append(100 * r["acc_adabn"])
    for r in E4:
        m = r["model"]
        s = -1 if m == "physics_rule" else r["seed"]
        per[f"E4 {m} accuracy"][s].append(100 * r["acc"])
        for c, v in zip(CLS, r["recall"]):
            per[f"E4 {m} recall {c}"][s].append(100 * v)
    for r in E5:
        m, s = r["model"], r["seed"]
        per[f"E5 {m} balanced acc"][s].append(100 * r["balanced_acc"])
        for c, v in zip(CLS, r["recall"]):
            per[f"E5 {m} recall {c}"][s].append(100 * v)
    return {k: {s: float(np.mean(v)) for s, v in seeds.items()} for k, seeds in per.items()}


def order(keys) -> list[str]:
    """Same order as summary.md."""
    out = ["E1 same domain", "E2 cross-load, WDCNN", "E2 cross-load, WDCNN + AdaBN"]
    out += [f"E3 SNR {s:+d} dB" for s in SNRS]
    for m in ("WDCNN", "physics_rule", "hybrid"):
        out += [f"E4 {m} accuracy"] + [f"E4 {m} recall {c}" for c in CLS]
    for p in ("A->B", "A->C", "B->A", "B->C", "C->A", "C->B"):
        out += [f"E2 {p} WDCNN", f"E2 {p} + AdaBN"]
    for m in ("physics_rule", "physics_rule_wrong_geometry", "WDCNN", "WDCNN+AdaBN", "hybrid", "hybrid+AdaBN"):
        out += [f"E5 {m} balanced acc"] + [f"E5 {m} recall {c}" for c in CLS]
    return [k for k in out if k in keys]


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # tables contain ± and arrows; Windows consoles default to cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", nargs="+", default=["results/repro"],
                    help="reference run directories, pooled (default: committed JAX results)")
    ap.add_argument("--new", nargs="+", default=["results/repro_torch"],
                    help="directories of the run to compare, pooled (default: PyTorch backend)")
    ap.add_argument("--ref-name", default="JAX (CPU)")
    ap.add_argument("--new-name", default="PyTorch (GPU)")
    ap.add_argument("--out", default=None, help="default: <new>/COMPARISON.md")
    ap.add_argument("--notes", nargs="*", default=[], help="Markdown files appended verbatim (e.g. investigations)")
    a = ap.parse_args()
    A, B = metrics([Path(d) for d in a.ref]), metrics([Path(d) for d in a.new])
    rows, flagged = [], []
    for k in order(A.keys() & B.keys()):
        va, vb = np.array(list(A[k].values())), np.array(list(B[k].values()))
        ma, mb = va.mean(), vb.mean()
        sd = max(va.std(), vb.std())
        tol = max(2.0, 2 * sd)
        flag = abs(mb - ma) > tol
        if flag:
            flagged.append(k)
        rows.append(f"| {k} | {ma:.1f} ± {va.std():.1f} | {mb:.1f} ± {vb.std():.1f} | {mb - ma:+.1f} | "
                     f"{tol:.1f} | {'**FLAG**' if flag else ''} |")
    head = [
        f"# Cross-implementation check: {a.ref_name} vs {a.new_name}",
        "",
        f"Reference: {', '.join(f'`{d}`' for d in a.ref)}. Compared: {', '.join(f'`{d}`' for d in a.new)}. "
        "Generated by `scripts/compare_backends.py`",
        "from the raw JSON-lines files of both runs; every metric of `results/repro/summary.md` present in both is listed.",
        "",
        "Values are mean ± seed SD in %. Seed SD = population SD across seeds of the per-seed value",
        "(for E2/E4 first averaged over the train->test pairs), so it differs from the ± column of",
        "summary.md, which for E2/E4 is the spread over pairs x seeds. Diff = compared - reference.",
        "Flagged when |diff| > tolerance = max(2 percentage points, 2 x the larger seed SD).",
        "The physics rule does not depend on the network, so its rows check the pipeline only.",
        "",
        f"**{len(flagged)} of {len(rows)} metrics flagged.**",
        "",
        f"| Metric | {a.ref_name} | {a.new_name} | Diff (pp) | Tolerance (pp) | |",
        "|---|---|---|---|---|---|",
    ]
    out = Path(a.out) if a.out else Path(a.new[0]) / "COMPARISON.md"
    notes = [x for f in a.notes for x in ("", Path(f).read_text(encoding="utf-8").rstrip())]
    out.write_text("\n".join(head + rows + notes) + "\n", encoding="utf-8")
    print("\n".join(head + rows))
    if flagged:
        print("\nFlagged:", ", ".join(flagged))


if __name__ == "__main__":
    main()
