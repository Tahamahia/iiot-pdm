"""Before/after table for the switch from batch-averaged to exact AdaBN.

Reads the AdaBN metrics (E2 cross-load + AdaBN, E5 WDCNN+AdaBN and hybrid+AdaBN) of both backends
from a git revision made before the change and from the working tree, and writes a Markdown
table with mean ± seed SD (population, %) and the change. The rows without AdaBN are listed too:
training is unchanged, so they must not move (a check that only the AdaBN step changed).

Usage:  python scripts/adabn_before_after.py --rev 7f06157 --out results/adabn_exact_before_after.md
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RUNS = {"JAX": "results/repro", "PyTorch": "results/repro_torch"}
CLS = ["Healthy", "Inner", "Outer", "Ball"]


def read(rev: str | None, path: str) -> list[dict]:
    if rev is None:
        p = Path(path)
        text = p.read_text(encoding="utf-8") if p.exists() else ""
    else:
        text = subprocess.run(["git", "show", f"{rev}:{path}"], capture_output=True, text=True).stdout
    return [json.loads(l) for l in text.splitlines() if l.strip()]


def metrics(rev, d) -> dict[str, dict[int, float]]:
    per = defaultdict(lambda: defaultdict(list))
    for r in read(rev, f"{d}/results.jsonl"):
        if r["exp"] == "E2":
            per["E2 cross-load, WDCNN"][r["seed"]].append(100 * r["acc"])
            per["E2 cross-load, WDCNN + AdaBN"][r["seed"]].append(100 * r["acc_adabn"])
            per[f"E2 {r['pair']} + AdaBN"][r["seed"]].append(100 * r["acc_adabn"])
    for r in read(rev, f"{d}/e5.jsonl"):
        if r["seed"] < 0:
            continue
        per[f"E5 {r['model']} balanced acc"][r["seed"]].append(100 * r["balanced_acc"])
        for c, v in zip(CLS, r["recall"]):
            per[f"E5 {r['model']} recall {c}"][r["seed"]].append(100 * v)
    return {k: {s: float(np.mean(v)) for s, v in ss.items()} for k, ss in per.items()}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev", default="7f06157", help="git revision with the batch-averaged AdaBN results")
    ap.add_argument("--out", default="results/adabn_exact_before_after.md")
    a = ap.parse_args()
    lines = ["# AdaBN: batch-averaged (before) vs exact population statistics (after)", "",
             f"Before: commit `{a.rev}`. After: working tree. Mean ± seed SD (population) over seeds 0 1 2, in %.",
             "Rows without AdaBN must not change (same training); they check that only AdaBN moved.", "",
             "| Backend | Metric | Before | After | Change (pp) |", "|---|---|---|---|---|"]
    for name, d in RUNS.items():
        old, new = metrics(a.rev, d), metrics(None, d)
        keys = [k for k in old if k in new]
        keys.sort(key=lambda k: (k[:2], "AdaBN" not in k, k))
        for k in keys:
            vo, vn = np.array(list(old[k].values())), np.array(list(new[k].values()))
            lines.append(f"| {name} | {k} | {vo.mean():.1f} ± {vo.std():.1f} | {vn.mean():.1f} ± {vn.std():.1f} "
                         f"| {vn.mean() - vo.mean():+.1f} |")
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
