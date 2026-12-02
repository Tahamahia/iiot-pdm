# E3 noise robustness vs first-layer kernel width

Ours: backend torch, seeds 0 1 2, mean ± SD (population) in %, trained on clean signals (loads 1-3), tested on the same 750 held-out windows with white noise.
Paper: Zhang et al. (2017), Table 4. Diff = ours - paper (percentage points).
Reproducibility study only: no kernel is selected from these test numbers.

| First kernel | Source | -4 dB | -2 dB | +0 dB | +2 dB | +4 dB | +6 dB | +8 dB | +10 dB | Clean (E1) |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | ours | 21.6 ± 7.4 | 37.8 ± 6.0 | 52.6 ± 3.4 | 67.4 ± 1.2 | 79.2 ± 1.9 | 92.0 ± 1.1 | 97.9 ± 0.2 | 99.1 ± 0.2 | 99.7 ± 0.0 |
| 16 | paper | 27.14 | 40.89 | 55.37 | 72.03 | 85.71 | 94.58 | 98.41 | 99.35 | |
| 16 | diff | -5.6 | -3.1 | -2.8 | -4.7 | -6.5 | -2.6 | -0.5 | -0.3 | |
| 64 | ours | 26.7 ± 6.9 | 38.2 ± 4.5 | 59.9 ± 3.5 | 75.7 ± 3.1 | 88.9 ± 1.4 | 96.8 ± 0.5 | 98.9 ± 0.3 | 99.3 ± 0.1 | 99.6 ± 0.1 |
| 64 | paper | 51.75 | 67.15 | 82.03 | 93.06 | 98.07 | 99.29 | 99.79 | 99.81 | |
| 64 | diff | -25.1 | -28.9 | -22.1 | -17.3 | -9.1 | -2.4 | -0.9 | -0.5 | |
| 112 | ours | 25.5 ± 5.3 | 45.6 ± 5.5 | 66.3 ± 2.0 | 80.0 ± 1.1 | 92.9 ± 2.1 | 98.1 ± 1.0 | 99.2 ± 0.3 | 99.4 ± 0.2 | 99.7 ± 0.1 |
| 112 | paper | 66.95 | 80.81 | 90.51 | 97.01 | 98.88 | 99.54 | 99.83 | 99.81 | |
| 112 | diff | -41.4 | -35.2 | -24.2 | -17.1 | -6.0 | -1.4 | -0.6 | -0.4 | |

Run-to-run check: the kernel-64 rows repeat `results/repro_torch/results.jsonl` (same code, backend and seeds, separate process). 27 of 27 per-seed accuracies are identical; max difference 0.0 pp, mean 0.0 pp. The two runs are bit-identical: training is reproducible for a given seed.
