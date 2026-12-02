"""E3 first-kernel sweep: our noise robustness next to Table 4 of Zhang et al. (2017).

Reads results/e3_kernel_sweep/results.jsonl (written by repro_wdcnn.py --exp E1 E3
--first-kernel K) and writes table.md in the same folder: for every first-layer kernel width,
our test accuracy (mean ± SD over seeds) at each SNR next to the paper's value, and E1 (clean).

This is a reproducibility study of the paper's Table 4, not a model selection: all kernels
are reported, and no kernel is chosen for later experiments from these test-set numbers.

Usage:  python scripts/e3_kernel_table.py [--dir results/e3_kernel_sweep]
"""
from __future__ import annotations

import argparse
import sys
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SNRS = [-4, -2, 0, 2, 4, 6, 8, 10]
# Zhang et al. (2017), Sensors 17(2):425, Table 4: WDCNN accuracy (%) vs first-layer kernel width
PAPER_TABLE4 = {
    16: [27.14, 40.89, 55.37, 72.03, 85.71, 94.58, 98.41, 99.35],
    64: [51.75, 67.15, 82.03, 93.06, 98.07, 99.29, 99.79, 99.81],
    112: [66.95, 80.81, 90.51, 97.01, 98.88, 99.54, 99.83, 99.81],
}


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # tables contain ± and arrows; Windows consoles default to cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/e3_kernel_sweep")
    ap.add_argument("--repeat-of", default="results/repro_torch/results.jsonl",
                    help="earlier E1/E3 run with the same backend and seeds (kernel 64) to quantify "
                         "run-to-run variation; skipped if the file does not exist")
    a = ap.parse_args()
    d = Path(a.dir)
    R = [json.loads(l) for l in open(d / "results.jsonl")]
    e3 = defaultdict(lambda: defaultdict(list))
    e1 = defaultdict(list)
    backends = sorted({r.get("backend", "?") for r in R})
    for r in R:
        k = r["first_kernel"]
        if r["exp"] == "E3":
            e3[k][r["snr_db"]].append(100 * r["acc"])
        elif r["exp"] == "E1":
            e1[k].append(100 * r["acc"])
    kernels = sorted(e3)
    seeds = sorted({r["seed"] for r in R})

    head = "| First kernel | Source | " + " | ".join(f"{s:+d} dB" for s in SNRS) + " | Clean (E1) |"
    lines = [
        "# E3 noise robustness vs first-layer kernel width",
        "",
        f"Ours: backend {', '.join(backends)}, seeds {' '.join(map(str, seeds))}, mean ± SD (population) in %, "
        "trained on clean signals (loads 1-3), tested on the same 750 held-out windows with white noise.",
        "Paper: Zhang et al. (2017), Table 4. Diff = ours - paper (percentage points).",
        "Reproducibility study only: no kernel is selected from these test numbers.",
        "",
        head,
        "|---|---|" + "---|" * (len(SNRS) + 1),
    ]
    for k in kernels:
        ours = [np.mean(e3[k][s]) for s in SNRS]
        sd = [np.std(e3[k][s]) for s in SNRS]
        lines.append(f"| {k} | ours | " + " | ".join(f"{m:.1f} ± {s:.1f}" for m, s in zip(ours, sd))
                     + f" | {np.mean(e1[k]):.1f} ± {np.std(e1[k]):.1f} |")
        if k in PAPER_TABLE4:
            p = PAPER_TABLE4[k]
            lines.append(f"| {k} | paper | " + " | ".join(f"{v:.2f}" for v in p) + " | |")
            lines.append(f"| {k} | diff | " + " | ".join(f"{m - v:+.1f}" for m, v in zip(ours, p)) + " | |")
    rep = Path(a.repeat_of)
    if rep.exists():
        # Same code, backend, seeds and kernel 64 run twice: any difference is run-to-run
        # non-determinism (e.g. cuDNN kernels on the GPU), which explicit seeds do not control.
        key = lambda r: (r["exp"], r["seed"], r.get("snr_db"))
        prev = {key(r): r["acc"] for r in map(json.loads, open(rep))
                if r["exp"] in ("E1", "E3") and r.get("first_kernel", 64) == 64
                and r.get("backend", backends[0]) in backends}
        now = {key(r): r["acc"] for r in R if r["first_kernel"] == 64}
        common = sorted(set(prev) & set(now), key=str)
        if common:
            dif = np.array([abs(prev[k] - now[k]) * 100 for k in common])
            same = int((dif == 0).sum())
            verdict = ("The two runs are bit-identical: training is reproducible for a given seed."
                       if same == len(common) else
                       "Training is not bit-reproducible here, so single-seed values vary between runs; "
                       "compare means over seeds.")
            lines += ["", f"Run-to-run check: the kernel-64 rows repeat `{rep.as_posix()}` (same code, backend "
                      f"and seeds, separate process). {same} of {len(common)} per-seed accuracies are "
                      f"identical; max difference {dif.max():.1f} pp, mean {dif.mean():.1f} pp. {verdict}"]
    (d / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
