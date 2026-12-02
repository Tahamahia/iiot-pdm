## Investigation after unifying the backends (commit 471123f)

Commit 471123f changed the PyTorch WDCNN in three ways and nothing else:

1. **Initialiser.** He normal N(0, 2/fan_in), output layer N(0, 1/fan_in), zero biases, the same
   as the JAX twin (was PyTorch's default U(±1/sqrt(fan_in)) with random biases). The paper does
   not report its initialiser. He normal was chosen because it matches the committed JAX
   reference and the ReLU architecture. It was not chosen from test results: it is the variant
   with the lower E3 accuracy (`../FINDINGS.md`).
2. **Seeded initialisation.** `WDCNNClassifier.fit` used to build the network *before*
   `set_seed()`, so the initial weights depended on whatever had run earlier in the process,
   not on the run's seed.
3. **Deterministic GPU mode** (`train.enable_determinism`): deterministic cuDNN, benchmark off,
   `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`.

The JAX code and `results/repro` are unchanged.

### Reproducibility is now exact

`results/e3_kernel_sweep` (kernel 64) repeats the E1/E3 runs of `results/repro_torch` in a
separate process, with different experiments run before it and a second GPU job running in
parallel. All 27 per-seed accuracies are identical (`../../../e3_kernel_sweep/table.md`).

The previous run-to-run variation (5 of 27 identical, up to 10.7 pp) had two causes, not only
the GPU as first stated. Seed 0's initial weights differed between the two runs because of item
2 (max difference 10.7 pp, mean 3.2). Seeds 1 and 2 had the same initial weights in both runs
(each was built right after the previous seed's `set_seed`), yet still differed by up to 2.7 and
9.2 pp. That part was GPU non-determinism (item 3).

### Cross-implementation check: 7 flags → 1 flag (3 seeds)

`../../COMPARISON.md` (above) flags only **E3 at −2 dB** (JAX 49.3 ± 4.2, PyTorch 38.2 ± 4.5).
E3 at 0 dB is just inside the tolerance (−6.8 vs 7.0 pp). All E5 rows now agree, including
outer-race recall (WDCNN 39.1 vs 43.1, hybrid 60.2 vs 63.0). That confirms the initialiser as the
main cause of the earlier E5 flags. PyTorch AdaBN healthy recall is still lower and more
variable (91.5 ± 6.5 vs 98.1 ± 1.9 %; not flagged). This matches the remaining AdaBN difference
(item 3 of `../FINDINGS.md`).

### Is the E3 −2 dB flag the remaining partial-batch difference? No.

PyTorch trains on the last partial batch of every epoch (19 800 = 309 × 64 + 24); JAX drops it.
`torch_droplast/` reruns PyTorch E1/E3 with the batch dropped (`diag_backend_init.py --drop-last`,
seeds 0-7). Seeds 0-2 at −2 dB give 38.8 / 42.8 / 33.6 % with the batch dropped vs
41.5 / 41.3 / 31.9 % without. Over 8 seeds the means agree within 1.8 pp at every SNR (table
below). The partial batch is not the cause.

### Is it seed noise? Mostly: with 8 seeds per backend nothing is flagged

Seeds 3-7 were added for both backends (`jax_seeds3-7/`, `torch_seeds3-7/`; diagnostic only, not
part of the 3-seed protocol). `COMPARISON_E1E3_8seeds.md` pools them with seeds 0-2 for E1/E3; its
E2/E4/E5 rows are still 3 seeds. **0 of 68 metrics flagged.**

| E3, 8 seeds (mean ± SD, %) | −4 dB | −2 dB | 0 dB | +2 dB | +4 dB | +6 dB | +8 dB | +10 dB | E1 |
|---|---|---|---|---|---|---|---|---|---|
| JAX | 27.7 ± 6.1 | 48.9 ± 5.3 | 68.3 ± 4.6 | 81.5 ± 6.2 | 91.4 ± 4.2 | 97.4 ± 1.5 | 98.8 ± 0.3 | 99.3 ± 0.3 | 99.7 ± 0.0 |
| PyTorch | 25.8 ± 5.4 | 42.9 ± 6.0 | 63.1 ± 4.2 | 77.5 ± 3.5 | 91.2 ± 2.6 | 97.6 ± 0.8 | 99.1 ± 0.3 | 99.4 ± 0.1 | 99.7 ± 0.2 |
| PyTorch, partial batch dropped | 24.0 ± 4.6 | 42.5 ± 4.8 | 63.0 ± 3.9 | 77.2 ± 3.3 | 90.9 ± 2.7 | 97.8 ± 0.6 | 99.1 ± 0.3 | 99.3 ± 0.2 | 99.7 ± 0.1 |

With 8 seeds the −2 dB gap halves (−11.1 → −6.0 pp). The 3-seed value was partly an unlucky
draw: low-SNR accuracy has a seed SD of 5-6 pp, so 3-seed means can differ by about 10 pp by
chance. A smaller PyTorch deficit of 4-6 pp at −2 to +2 dB remains, about 2 standard errors
(Welch t = −2.0 at −2 dB, −2.2 at 0 dB, 8 seeds each). It is within the project's agreement rule
but not clearly zero. Differences that were not unified and not isolated:

* the random streams (initial draws, shuffle order: `jax.random` + NumPy vs `torch.randperm`);
* floating-point arithmetic (XLA on the CPU vs cuDNN on the GPU).

Neither is a modelling choice.

**Consequence.** E3 claims at −4 to +2 dB need more than 3 seeds; at least 8 would be safer.
That is an observation from this check, not a change to the protocol; the protocol is the user's
decision.
