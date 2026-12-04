"""E3 / E3b first-kernel sweep: our noise robustness next to Tables 4 and 5 of Zhang et al. (2017).

Reads results/e3_kernel_sweep/results.jsonl (written by repro_wdcnn.py --exp E1 E3 E3b
--first-kernel K) and writes table.md in the same folder:
  * E3  (BN statistics from training) next to the paper's Table 4 (WDCNN without AdaBN);
  * E3b (BN statistics re-estimated, exact AdaBN, on each SNR's unlabelled noisy test windows)
    next to the paper's Table 5 (WDCNN with AdaBN);
  * a backend cross-check (default results_jax.jsonl, kernel 64): JAX vs PyTorch per SNR, flagged
    when |diff| > max(2 pp, 2 x the larger seed SD), the rule of scripts/compare_backends.py.
Values are mean ± population SD over seeds, in %.

This is a reproducibility study of the paper's Tables 4 and 5, not a model selection: all kernels
are reported, and no kernel is chosen for later experiments from these test-set numbers.

Usage:  python scripts/e3_kernel_table.py [--dir results/e3_kernel_sweep]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SNRS = [-4, -2, 0, 2, 4, 6, 8, 10]
# Zhang et al. (2017), Sensors 17(2):425. Accuracy (%) vs first-layer kernel width at SNR -4..10 dB.
PAPER = {
    # Table 4: WDCNN, BN statistics from training
    "E3": {16: [27.14, 40.89, 55.37, 72.03, 85.71, 94.58, 98.41, 99.35],
           64: [51.75, 67.15, 82.03, 93.06, 98.07, 99.29, 99.79, 99.81],
           112: [66.95, 80.81, 90.51, 97.01, 98.88, 99.54, 99.83, 99.81]},
    # Table 5: WDCNN with AdaBN on the noisy test data
    "E3b": {16: [81.84, 90.38, 95.66, 98.45, 99.01, 99.54, 99.75, 99.77],
            64: [92.56, 96.79, 98.77, 99.49, 99.67, 99.83, 99.87, 99.93],
            112: [91.70, 96.31, 98.68, 99.43, 99.67, 99.79, 99.89, 99.91]},
}
TABLE = {"E3": "Table 4", "E3b": "Table 5"}


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path)] if path.exists() else []


def by_kernel(R):
    """exp -> kernel -> snr -> [acc % per seed]; E1 under snr None."""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in R:
        out[r["exp"]][r.get("first_kernel", 64)][r.get("snr_db")].append(100 * r["acc"])
    return out


def ms(v):
    return f"{np.mean(v):.1f} ± {np.std(v):.1f}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # tables contain ±; Windows consoles default to cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/e3_kernel_sweep")
    ap.add_argument("--jax", default=None, help="JAX cross-check run (default <dir>/results_jax.jsonl)")
    ap.add_argument("--repeat-of", default="results/repro_torch/results.jsonl",
                    help="earlier E1/E3 run with the same backend and seeds (kernel 64) to quantify "
                         "run-to-run variation; skipped if the file does not exist")
    a = ap.parse_args()
    d = Path(a.dir)
    R = load(d / "results.jsonl")
    K = by_kernel(R)
    backends = sorted({r.get("backend", "?") for r in R})
    seeds = sorted({r["seed"] for r in R})
    lines = [
        "# E3 / E3b noise robustness vs first-layer kernel width",
        "",
        f"Ours: backend {', '.join(backends)}, seeds {' '.join(map(str, seeds))} ({len(seeds)} seeds), "
        "mean ± SD (population) in %. Trained on clean signals (loads 1-3); tested on the same 750 "
        "held-out windows with white noise (the same noise draw for E3 and E3b).",
        "E3: BN statistics from training, next to Zhang et al. (2017) Table 4. E3b: BN statistics "
        "re-estimated (exact AdaBN) on each SNR's unlabelled noisy test windows, next to Table 5. "
        "The paper notes that AdaBN \"requires statistical knowledge of the whole test data\": E3b "
        "uses the test inputs (not their labels) and is not a deployable on-line setting.",
        "Diff = ours - paper (percentage points). Reproducibility study only: no kernel is selected "
        "from these test numbers.",
    ]
    for exp in ("E3", "E3b"):
        if exp not in K:
            continue
        extra = " Clean (E1) |" if exp == "E3" else ""
        lines += ["", f"## {exp} vs {TABLE[exp]}", "",
                  "| First kernel | Source | " + " | ".join(f"{s:+d} dB" for s in SNRS) + " |" + extra,
                  "|---|---|" + "---|" * (len(SNRS) + (exp == "E3"))]
        for k in sorted(K[exp]):
            ours = [np.mean(K[exp][k][s]) for s in SNRS]
            e1 = f" {ms(K['E1'][k][None])} |" if exp == "E3" and k in K["E1"] else (" |" if extra else "")
            lines.append(f"| {k} | ours | " + " | ".join(ms(K[exp][k][s]) for s in SNRS) + " |" + e1)
            if k in PAPER[exp]:
                p = PAPER[exp][k]
                pad = " |" if extra else ""
                lines.append(f"| {k} | paper | " + " | ".join(f"{v:.2f}" for v in p) + " |" + pad)
                lines.append(f"| {k} | diff | " + " | ".join(f"{m - v:+.1f}" for m, v in zip(ours, p)) + " |" + pad)

    jx = Path(a.jax) if a.jax else d / "results_jax.jsonl"
    RJ = load(jx)
    if RJ:
        KJ = by_kernel(RJ)
        sj = sorted({r["seed"] for r in RJ})
        lines += ["", "## Backend cross-check: JAX (CPU) vs PyTorch (GPU)", "",
                  f"`{jx.as_posix()}`, seeds {' '.join(map(str, sj))}. Flag when |diff| > max(2 pp, "
                  "2 x the larger seed SD) (rule of `scripts/compare_backends.py`); same seeds in both.", "",
                  "| Exp | First kernel | SNR | JAX | PyTorch | Diff (pp) | Tolerance | |",
                  "|---|---|---|---|---|---|---|---|"]
        nflag = ntot = 0
        for exp in ("E1", "E3", "E3b"):
            for k in sorted(KJ.get(exp, {})):
                for s in ([None] if exp == "E1" else SNRS):
                    vj = [v for v in KJ[exp][k][s]]
                    vt = [v for v in K[exp][k][s]] if k in K.get(exp, {}) else []
                    rt = {r["seed"]: 100 * r["acc"] for r in R if r["exp"] == exp
                          and r.get("first_kernel", 64) == k and r.get("snr_db") == s}
                    vt = [rt[x] for x in sj if x in rt]          # same seeds as the JAX run
                    if not vj or not vt:
                        continue
                    diff = np.mean(vt) - np.mean(vj)
                    tol = max(2.0, 2 * max(np.std(vj), np.std(vt)))
                    flag = abs(diff) > tol
                    nflag += flag; ntot += 1
                    lines.append(f"| {exp} | {k} | {'clean' if s is None else f'{s:+d} dB'} | {ms(vj)} | "
                                 f"{ms(vt)} | {diff:+.1f} | {tol:.1f} | {'**FLAG**' if flag else ''} |")
        lines.insert(len(lines) - 2 - ntot, f"**{nflag} of {ntot} rows flagged.**\n")

    rep = Path(a.repeat_of)
    if rep.exists():
        # Same code, backend, seeds and kernel 64 run twice: any difference is run-to-run variation
        key = lambda r: (r["exp"], r["seed"], r.get("snr_db"))
        prev = {key(r): r["acc"] for r in map(json.loads, open(rep))
                if r["exp"] in ("E1", "E3") and r.get("first_kernel", 64) == 64
                and r.get("backend", backends[0]) in backends}
        now = {key(r): r["acc"] for r in R if r["first_kernel"] == 64 and r["exp"] in ("E1", "E3")}
        common = sorted(set(prev) & set(now), key=str)
        if common:
            dif = np.array([abs(prev[k] - now[k]) * 100 for k in common])
            same = int((dif == 0).sum())
            verdict = ("The two runs are bit-identical: training is reproducible for a given seed."
                       if same == len(common) else
                       "Training is not bit-reproducible here, so single-seed values vary between runs; "
                       "compare means over seeds.")
            lines += ["", f"Run-to-run check: the kernel-64 E1/E3 rows repeat `{rep.as_posix()}` (same code, "
                      f"backend and seeds, separate process). {same} of {len(common)} shared per-seed "
                      f"accuracies are identical; max difference {dif.max():.1f} pp, mean {dif.mean():.1f} pp. "
                      f"{verdict}"]
    (d / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
