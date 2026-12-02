# E3 noise robustness vs first-layer kernel width

Ours: backend torch, seeds 0 1 2, mean ± SD (population) in %, trained on clean signals (loads 1-3), tested on the same 750 held-out windows with white noise.
Paper: Zhang et al. (2017), Table 4. Diff = ours - paper (percentage points).
Reproducibility study only: no kernel is selected from these test numbers.

| First kernel | Source | -4 dB | -2 dB | +0 dB | +2 dB | +4 dB | +6 dB | +8 dB | +10 dB | Clean (E1) |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | ours | 30.3 ± 5.4 | 46.2 ± 4.5 | 58.5 ± 7.2 | 72.4 ± 6.5 | 87.5 ± 2.6 | 96.8 ± 0.3 | 98.6 ± 0.1 | 99.1 ± 0.1 | 99.7 ± 0.3 |
| 16 | paper | 27.14 | 40.89 | 55.37 | 72.03 | 85.71 | 94.58 | 98.41 | 99.35 | |
| 16 | diff | +3.2 | +5.3 | +3.2 | +0.3 | +1.8 | +2.2 | +0.2 | -0.3 | |
| 64 | ours | 38.8 ± 5.8 | 55.1 ± 6.4 | 71.3 ± 5.4 | 84.7 ± 5.6 | 95.3 ± 1.9 | 98.9 ± 0.2 | 99.2 ± 0.3 | 99.5 ± 0.1 | 99.9 ± 0.1 |
| 64 | paper | 51.75 | 67.15 | 82.03 | 93.06 | 98.07 | 99.29 | 99.79 | 99.81 | |
| 64 | diff | -12.9 | -12.1 | -10.7 | -8.3 | -2.7 | -0.4 | -0.6 | -0.3 | |
| 112 | ours | 38.7 ± 6.6 | 58.0 ± 4.7 | 77.5 ± 4.8 | 91.0 ± 3.4 | 98.2 ± 0.9 | 99.3 ± 0.1 | 99.5 ± 0.2 | 99.9 ± 0.0 | 99.9 ± 0.1 |
| 112 | paper | 66.95 | 80.81 | 90.51 | 97.01 | 98.88 | 99.54 | 99.83 | 99.81 | |
| 112 | diff | -28.3 | -22.9 | -13.0 | -6.0 | -0.7 | -0.3 | -0.3 | +0.1 | |

Run-to-run check: the kernel-64 rows repeat `results/repro_torch/results.jsonl` (same code, backend and seeds). 5 of 27 per-seed accuracies are identical; max difference 10.7 pp, mean 2.2 pp. Training is not bit-reproducible here (most likely non-deterministic cuDNN kernels on the GPU; deterministic mode is not enabled), so single-seed values vary between runs; compare means over seeds.
