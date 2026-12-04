# E3 / E3b noise robustness vs first-layer kernel width

Ours: backend torch, seeds 0 1 2 3 4 5 6 7 (8 seeds), mean ± SD (population) in %. Trained on clean signals (loads 1-3); tested on the same 750 held-out windows with white noise (the same noise draw for E3 and E3b).
E3: BN statistics from training, next to Zhang et al. (2017) Table 4. E3b: BN statistics re-estimated (exact AdaBN) on each SNR's unlabelled noisy test windows, next to Table 5. The paper notes that AdaBN "requires statistical knowledge of the whole test data": E3b uses the test inputs (not their labels) and is not a deployable on-line setting.
Diff = ours - paper (percentage points). Reproducibility study only: no kernel is selected from these test numbers.

## E3 vs Table 4

| First kernel | Source | -4 dB | -2 dB | +0 dB | +2 dB | +4 dB | +6 dB | +8 dB | +10 dB | Clean (E1) |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | ours | 25.4 ± 6.2 | 39.1 ± 4.0 | 50.9 ± 5.6 | 65.3 ± 8.3 | 78.7 ± 9.2 | 90.5 ± 8.3 | 96.4 ± 4.8 | 98.1 ± 2.8 | 99.8 ± 0.1 |
| 16 | paper | 27.14 | 40.89 | 55.37 | 72.03 | 85.71 | 94.58 | 98.41 | 99.35 | |
| 16 | diff | -1.8 | -1.7 | -4.4 | -6.7 | -7.0 | -4.1 | -2.0 | -1.2 | |
| 64 | ours | 25.8 ± 5.4 | 42.9 ± 6.0 | 63.1 ± 4.2 | 77.5 ± 3.5 | 91.2 ± 2.6 | 97.6 ± 0.8 | 99.1 ± 0.3 | 99.4 ± 0.1 | 99.7 ± 0.2 |
| 64 | paper | 51.75 | 67.15 | 82.03 | 93.06 | 98.07 | 99.29 | 99.79 | 99.81 | |
| 64 | diff | -26.0 | -24.3 | -19.0 | -15.6 | -6.9 | -1.7 | -0.7 | -0.5 | |
| 112 | ours | 29.4 ± 5.3 | 48.8 ± 5.6 | 67.3 ± 3.3 | 82.8 ± 2.5 | 94.1 ± 1.8 | 98.4 ± 0.7 | 99.3 ± 0.3 | 99.5 ± 0.2 | 99.8 ± 0.2 |
| 112 | paper | 66.95 | 80.81 | 90.51 | 97.01 | 98.88 | 99.54 | 99.83 | 99.81 | |
| 112 | diff | -37.5 | -32.0 | -23.2 | -14.2 | -4.8 | -1.1 | -0.6 | -0.3 | |

## E3b vs Table 5

| First kernel | Source | -4 dB | -2 dB | +0 dB | +2 dB | +4 dB | +6 dB | +8 dB | +10 dB |
|---|---|---|---|---|---|---|---|---|---|
| 16 | ours | 77.6 ± 2.0 | 88.5 ± 1.5 | 94.2 ± 1.3 | 97.4 ± 0.7 | 98.7 ± 0.4 | 99.2 ± 0.2 | 99.4 ± 0.2 | 99.6 ± 0.2 |
| 16 | paper | 81.84 | 90.38 | 95.66 | 98.45 | 99.01 | 99.54 | 99.75 | 99.77 |
| 16 | diff | -4.3 | -1.8 | -1.5 | -1.0 | -0.3 | -0.3 | -0.4 | -0.2 |
| 64 | ours | 87.3 ± 1.9 | 93.9 ± 1.4 | 97.8 ± 0.3 | 98.9 ± 0.2 | 99.2 ± 0.1 | 99.3 ± 0.1 | 99.5 ± 0.2 | 99.5 ± 0.1 |
| 64 | paper | 92.56 | 96.79 | 98.77 | 99.49 | 99.67 | 99.83 | 99.87 | 99.93 |
| 64 | diff | -5.2 | -2.9 | -1.0 | -0.6 | -0.5 | -0.5 | -0.4 | -0.4 |
| 112 | ours | 89.8 ± 2.6 | 95.6 ± 1.5 | 98.0 ± 0.6 | 99.0 ± 0.2 | 99.3 ± 0.1 | 99.4 ± 0.1 | 99.5 ± 0.1 | 99.6 ± 0.1 |
| 112 | paper | 91.70 | 96.31 | 98.68 | 99.43 | 99.67 | 99.79 | 99.89 | 99.91 |
| 112 | diff | -1.9 | -0.7 | -0.6 | -0.4 | -0.4 | -0.4 | -0.4 | -0.3 |

## Backend cross-check: JAX (CPU) vs PyTorch (GPU)

`results/e3_kernel_sweep/results_jax.jsonl`, seeds 0 1 2 3 4 5 6 7. Flag when |diff| > max(2 pp, 2 x the larger seed SD) (rule of `scripts/compare_backends.py`); same seeds in both.

**0 of 17 rows flagged.**

| Exp | First kernel | SNR | JAX | PyTorch | Diff (pp) | Tolerance | |
|---|---|---|---|---|---|---|---|
| E1 | 64 | clean | 99.7 ± 0.1 | 99.7 ± 0.2 | +0.0 | 2.0 |  |
| E3 | 64 | -4 dB | 28.8 ± 6.1 | 25.8 ± 5.4 | -3.0 | 12.1 |  |
| E3 | 64 | -2 dB | 49.5 ± 5.8 | 42.9 ± 6.0 | -6.6 | 12.0 |  |
| E3 | 64 | +0 dB | 68.9 ± 4.5 | 63.1 ± 4.2 | -5.8 | 8.9 |  |
| E3 | 64 | +2 dB | 81.5 ± 6.4 | 77.5 ± 3.5 | -4.0 | 12.8 |  |
| E3 | 64 | +4 dB | 91.5 ± 4.1 | 91.2 ± 2.6 | -0.4 | 8.3 |  |
| E3 | 64 | +6 dB | 97.5 ± 1.4 | 97.6 ± 0.8 | +0.0 | 2.7 |  |
| E3 | 64 | +8 dB | 98.8 ± 0.3 | 99.1 ± 0.3 | +0.2 | 2.0 |  |
| E3 | 64 | +10 dB | 99.3 ± 0.3 | 99.4 ± 0.1 | +0.1 | 2.0 |  |
| E3b | 64 | -4 dB | 88.5 ± 2.7 | 87.3 ± 1.9 | -1.1 | 5.4 |  |
| E3b | 64 | -2 dB | 95.0 ± 1.8 | 93.9 ± 1.4 | -1.0 | 3.5 |  |
| E3b | 64 | +0 dB | 97.8 ± 0.6 | 97.8 ± 0.3 | -0.0 | 2.0 |  |
| E3b | 64 | +2 dB | 98.9 ± 0.2 | 98.9 ± 0.2 | -0.0 | 2.0 |  |
| E3b | 64 | +4 dB | 99.1 ± 0.2 | 99.2 ± 0.1 | +0.1 | 2.0 |  |
| E3b | 64 | +6 dB | 99.3 ± 0.1 | 99.3 ± 0.1 | +0.0 | 2.0 |  |
| E3b | 64 | +8 dB | 99.3 ± 0.1 | 99.5 ± 0.2 | +0.1 | 2.0 |  |
| E3b | 64 | +10 dB | 99.5 ± 0.1 | 99.5 ± 0.1 | +0.0 | 2.0 |  |

Run-to-run check: the kernel-64 E1/E3 rows repeat `results/repro_torch/results.jsonl` (same code, backend and seeds, separate process). 27 of 27 shared per-seed accuracies are identical; max difference 0.0 pp, mean 0.0 pp. The two runs are bit-identical: training is reproducible for a given seed.
