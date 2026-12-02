# Virtual IIoT Platform for Predictive Maintenance

EE599 Graduation Project, Electrical and Electronic Engineering, University of Tripoli
Student: Muhannad Shanqir · Supervisor: Dr. Ramadan Al-Tuwaibi

A fully virtual Industrial IoT chain (emulated sensors → Modbus TCP / OPC UA → MQTT → edge
analytics → historian & SCADA dashboard) driven by real vibration data recorded on physical
bearing test rigs (CWRU, later Paderborn / NASA IMS).

**Base papers.** (1) Zhang et al., *Sensors* 17(2):425, 2017 — WDCNN, the model we reproduce and
extend. (2) Hendriks, Dumond & Knox, *MSSP* 169:108732, 2022 — the leakage-free evaluation
framework we adopt. Physics reference: Smith & Randall, *MSSP* 64–65, 2015. See `CLAUDE.md`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"                                 # + torch (GPU) or "jax[cpu]"
python scripts/fetch_cwru.py                            # ~480 MB of real vibration records -> data/cwru (Windows, Linux, macOS)
pytest                                                  # unit tests (kinematics + DSP)
python scripts/phase1_verify.py && python scripts/phase1_figures.py            # Phase 1
python scripts/repro_wdcnn.py --exp E4 E2 E1 E3 --seeds 0 1 2 --backend torch  # Phase 2
python scripts/e4_leakage_free.py --backend torch
python scripts/e5_unseen_bearing.py --backend torch
python scripts/repro_figures.py
```

MATLAB cross-check (Signal Processing Toolbox R2018a+): `cd matlab; T = verify_phase1();`

## Layout

```
src/pdm/
  bearing.py                 bearing kinematics: FTF, BPFO, BPFI, BSF from geometry and speed
  datasets/cwru.py           loader for CWRU .mat records (labels, speed, resampling, DE/FE channel)
  datasets/protocols.py      WDCNN protocol (base paper) and leakage-free fault-size protocol
  dsp/features.py            time-domain condition indicators
  dsp/envelope.py            spectral kurtosis, cepstral pre-whitening, squared envelope spectrum
  dsp/kinematic_features.py  order-normalised envelope evidence at the fault orders
  diagnosis.py               training-free diagnosis from evidence at the defect frequencies
  models/wdcnn.py            WDCNN in PyTorch (GPU) + AdaBN
  models/wdcnn_jax.py        WDCNN in JAX (CPU), architecturally identical
matlab/verify_phase1.m       independent MATLAB re-computation of Phase 1
scripts/                     experiments and figures (results are JSON lines -> figures)
results/phase1, results/repro
```

## Phase 1 — envelope analysis verified against bearing theory (64 CWRU records)

| Pre-processing | Healthy | Inner race | Outer race | Ball | Overall |
|---|---|---|---|---|---|
| Spectral-kurtosis band-pass | 4/4 | 12/16 | 22/28 | 4/16 | 66 % |
| Cepstral pre-whitening | 4/4 | 12/16 | 24/28 | 4/16 | 69 % |

Thresholds calibrated on healthy records only. 39 of 40 detected faults sit within 0.7 % of the
theoretical defect frequency. Misses concentrate in IR028, OR014@6 and the ball faults, in line
with Smith & Randall (2015).

## Phase 2 — base paper reproduced, then evaluated honestly

Full numbers: `results/repro/summary.md`; figures 5-7 in `results/repro/`.

* **Reproduction (E1-E3).** Same-domain and cross-load results match or exceed the paper; our model
  is less noise-robust than reported at low SNR (open question: unreported training details and
  the first-layer kernel, which later work shows the network is very sensitive to).
* **Two implementations agree.** The PyTorch (GPU) and JAX (CPU) WDCNN share one initialiser
  (He normal; the paper does not report one), and GPU training is deterministic, so a seed
  reproduces bit for bit. Cross-check: `results/repro_torch/COMPARISON.md` (1 of 68 metrics
  flagged with 3 seeds, 0 with 8 seeds for E1/E3). Low-SNR E3 accuracy varies by 5-6 pp between
  seeds, and noise robustness depends on the initialiser.
  First-kernel sweep vs the paper's Table 4: `results/e3_kernel_sweep/table.md`.
* **Leakage-free (E4, fault-size split).** WDCNN falls from ~100 % to ~62 %. The training-free
  physics rule reaches ~58 % with the opposite strengths (inner/outer race vs ball). A simple
  fusion reaches ~80 %, but that rule was chosen on these splits, so it is optimistic.
* **Unseen bearings (E5, fan-end SKF 6203, never used in design).** WDCNN 59 %, hybrid 61 %;
  with AdaBN 61.5 % vs 64 %. The gain survives but is small: this is the research problem the
  thesis attacks (learned physics-guided fusion, ball faults).

## Roadmap

| Phase | Content | Status |
|---|---|---|
| 1 | Signal processing core verified against bearing kinematics | done |
| 2 | WDCNN reproduction, leakage-free evaluation, first hybrid, unseen-bearing test | done (preliminary) |
| 3 | Learned physics-guided model; Paderborn as second unseen dataset; ablations | next |
| 4 | Virtual field layer: emulators, Modbus TCP, OPC UA, MQTT gateway (Docker) | |
| 5 | Edge inference service, InfluxDB historian, Grafana SCADA dashboard, alarms | |
| 6 | Network-impairment study (tc netem): latency and packet loss vs diagnosis | |
| 7 | Thesis writing and defence | |

## References

* W. Zhang, G. Peng, C. Li, Y. Chen, Z. Zhang, "A new deep learning model for fault diagnosis with
  good anti-noise and domain adaptation ability on raw vibration signals," *Sensors* 17(2):425, 2017.
* J. Hendriks, P. Dumond, D. A. Knox, "Towards better benchmarking using the CWRU bearing fault
  dataset," *Mechanical Systems and Signal Processing* 169:108732, 2022.
* W. A. Smith, R. B. Randall, "Rolling element bearing diagnostics using the Case Western Reserve
  University data: A benchmark study," *MSSP* 64–65:100–131, 2015.
* R. B. Randall, J. Antoni, "Rolling element bearing diagnostics — A tutorial," *MSSP* 25(2), 2011.
* J. Antoni, "The spectral kurtosis: a useful tool for characterising non-stationary signals,"
  *MSSP* 20(2), 2006.
* Y. Li, N. Wang, J. Shi, J. Liu, X. Hou, "Revisiting batch normalization for practical domain
  adaptation" (AdaBN), arXiv:1603.04779, 2016.
* Case Western Reserve University Bearing Data Center.
