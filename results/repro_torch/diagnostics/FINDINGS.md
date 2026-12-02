## Investigation of the flagged metrics (before commit 471123f)

*Historical record.* This investigation was run on commit 4b1fbc0, when the PyTorch WDCNN used
PyTorch's default initialiser and built the network before seeding. "PyTorch native" below means
that version. Commit 471123f gave both backends the He-normal initialiser and made GPU training
deterministic; the current comparison is in `../COMPARISON.md`.

No model or training code was changed to make the numbers agree. The differences were
investigated with `scripts/diag_backend_init.py`, which swaps only the weight initialiser at run
time and calls the unmodified experiment scripts (E1/E3 and E5, seeds 0 1 2):

* **PyTorch + JAX-style init** (`diagnostics/torch_jaxinit/`): He normal, std sqrt(2/fan_in), zero biases.
* **JAX + PyTorch-style init** (`diagnostics/jax_torchinit/`): U(±1/sqrt(fan_in)) for weights and biases.

The two implementations share the architecture (Zhang et al. 2017, Table 2) but differ in:

1. **Weight initialisation.** PyTorch's default gives std 1/sqrt(3 fan_in) and random biases. The JAX
   code uses He normal (about 2.4x wider) with zero biases. For the 64-tap first layer that is
   std 0.072 vs 0.177.
2. **Last partial training batch.** PyTorch trains on it; JAX drops it (static shapes for jit).
3. **AdaBN.** PyTorch averages per-batch statistics with equal weight, including the final partial
   batch (E5: 15 batches of 500 + one of 420). JAX averages the 15 full batches only. The two
   versions also shuffle the target data with different random streams.

Full tables: `diagnostics/torch_jaxinit_vs_jax.md` and `diagnostics/jax_torchinit_vs_torch.md`
(0 of 39 metrics flagged in each). Flagged metrics across all four runs (mean ± seed SD, %):

| Metric | JAX native | PyTorch native | PyTorch + JAX init | JAX + PyTorch init |
|---|---|---|---|---|
| E3 SNR +4 dB | 89.3 ± 0.9 | 95.6 ± 1.3 | 90.0 ± 2.2 | 94.3 ± 1.3 |
| E3 SNR +6 dB | 96.5 ± 0.6 | 98.9 ± 0.3 | 97.7 ± 0.4 | 98.3 ± 0.5 |
| E5 WDCNN recall Outer | 39.1 ± 2.2 | 64.1 ± 2.1 | 46.4 ± 4.5 | 57.0 ± 10.1 |
| E5 WDCNN+AdaBN recall Outer | 41.2 ± 0.8 | 52.7 ± 0.7 | 46.9 ± 4.8 | 46.2 ± 6.6 |
| E5 hybrid balanced acc | 61.4 ± 0.6 | 64.0 ± 0.9 | 62.1 ± 1.2 | 61.6 ± 1.4 |
| E5 hybrid recall Outer | 60.2 ± 1.9 | 75.9 ± 0.6 | 64.2 ± 2.5 | 68.6 ± 4.6 |
| E5 hybrid+AdaBN recall Outer | 57.4 ± 0.9 | 64.9 ± 2.0 | 59.7 ± 3.4 | 59.0 ± 3.0 |
| E5 WDCNN+AdaBN recall Healthy (not flagged) | 98.1 ± 1.9 | 86.9 ± 14.9 | 79.2 ± 17.7 | 98.6 ± 1.9 |

### Conclusions

* **E3 (noise robustness): explained by the initialiser.** Swapping it moves each backend onto
  the other's result in both directions, within about 1.3 pp at +4 dB. With PyTorch's narrower
  default init, WDCNN is markedly more robust at +2 to +6 dB (e.g. 95.6 vs 89.3 % at +4 dB).
  Noise robustness is therefore sensitive to an unreported training detail. This bears on the
  open E3 gap to the paper: the committed JAX results are not the only defensible reproduction.
* **E5 (unseen fan-end bearings): only partly explained.** Swapping the initialiser moves
  outer-race recall toward the other backend but only partway (hybrid: 60.2 / 75.9 native,
  64.2 / 68.6 swapped). For the AdaBN rows, both swapped runs land between the two backends. The
  swapped runs pass the flag rule partly because their seed SDs are larger (up to 10 pp), which
  widens the tolerance. The remaining E5 difference is not attributed: items 2 and 3 above and
  seed noise on a small, hard test set (3 seeds) are candidates that were not isolated.
* **PyTorch AdaBN healthy recall is unstable across seeds** with either initialiser
  (66.1 / 56.8 % on one seed). The JAX AdaBN is stable with either (95.5-100 %). This follows the
  AdaBN code path (item 3), not the initialiser. Healthy windows are only 8 % of the unlabelled
  E5 target data (660 of 7920), so small changes in the re-estimated statistics can move the
  healthy decision boundary. Not yet isolated further.
* **Everything that does not involve the network agrees exactly** (physics rule in E4 and E5),
  and E1, E2 and E4 agree within tolerance.

**Consequence for the project rule** "results must agree within seed variance": they do for
E1, E2, E4 and the physics pipeline. They do not for E3 and E5, because the two implementations
are architecturally identical but not identically initialised or batched. Making them identical
is a code decision (which initialiser is "the" WDCNN) that was deliberately not taken here.

### Environment and runtime

* GPU: NVIDIA GeForce RTX 2060 SUPER (compute capability 7.5, 8 GiB), driver 610.88.
* PyTorch 2.15.0+cu132 (CUDA 13.2, cuDNN 9.26) in `.venv`. JAX 0.12.1 (CPU) for the JAX runs.
* Native PyTorch runs: repro_wdcnn E4 E2 E1 E3 7.5 min, e4_leakage_free 1.3 min,
  e5_unseen_bearing 1.3 min, figures < 0.1 min. Diagnostics (run in parallel): PyTorch + JAX
  init 5.3 min (GPU), JAX + PyTorch init 8.5 min (CPU).
