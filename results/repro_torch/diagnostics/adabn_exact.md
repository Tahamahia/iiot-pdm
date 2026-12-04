## Exact AdaBN (after commit 7f06157)

Both backends now replace the BN statistics with the exact population statistics of the
unlabelled target set, computed layer by layer (`models/wdcnn.adapt_bn`,
`models/wdcnn_jax.exact_adabn_state`). For the same weights and data the two implementations give
the same statistics (`tests/test_adabn.py`), and the result does not depend on the batch size.

Effect (`results/adabn_exact_before_after.md`): every AdaBN metric moved by at most 0.4 pp in
either backend; every metric without AdaBN is unchanged (same training).

**The E5 healthy-recall difference after AdaBN is therefore not caused by the AdaBN statistics.**
With exact AdaBN it remains: JAX 98.1 ± 1.8 %, PyTorch 91.4 ± 6.6 %, per seed
98.6 / 100.0 / 95.8 vs 100.0 / 83.9 / 90.2. The old batch-averaged versions already gave nearly
exact statistics: PyTorch used every window; JAX dropped 420 of 7920 after a random shuffle.
What remains is a property of the trained networks. Since the AdaBN step is now identical, the
candidates are the training differences that were not unified: random streams (initial draws,
shuffle order), the last partial training batch, and CPU vs GPU arithmetic. This is consistent
with the seed-to-seed spread in PyTorch's own runs (83.9 to 100 %). The difference is not
flagged: 6.7 pp < 2 x 6.6 pp.

**JAX before/after mixes in a platform effect, separated here.** The committed JAX results came
with the Phase 2 archive and were produced on another machine. Re-run here, the JAX predictions
*without* AdaBN differ from them by up to 0.7 pp per seed (E5), and 2 of 18 plain E2 accuracies
differ: CPU floating point is not bit-identical across machines. PyTorch was re-run on the same
machine and its rows without AdaBN are bit-identical. `diag_adabn_old_vs_exact.py` therefore
applies the old and the exact AdaBN to the same trained JAX networks (E5, seeds 0-2;
`adabn_old_vs_exact_jax.jsonl`). On this machine, JAX reproduces the new `e5.jsonl` bit for bit
(plain and exact AdaBN, all 3 seeds). Old → exact on identical weights: balanced accuracy
61.57 → 61.53 %; recall healthy 98.23 → 98.13, inner 84.98 → 84.95, outer 41.10 → 41.27,
ball 21.95 → 21.78 %. The AdaBN change itself is below 0.2 pp.

The cross-check now flags **E5 WDCNN recall Outer** (no AdaBN; JAX 39.0 ± 1.9 vs PyTorch
43.1 ± 1.5, diff +4.1, tolerance 3.7). It was +4.1 against a tolerance of 4.4 before: the JAX
seed SD shrank from 2.2 to 1.9 with the platform change, not the difference. Borderline; the
8-seed check of E3 showed that 3-seed tolerances are this fragile.
