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
python scripts/repro_wdcnn.py --exp E1 E3 E3b --seeds 0 1 2 3 4 5 6 7 --backend torch --first-kernel 64 \
       --out results/e3_kernel_sweep/results.jsonl                           # noise: 8 seeds
python scripts/e3_kernel_table.py
python scripts/e6_daes_dev.py                                                 # Phase 3a (CWRU dev)
python scripts/fetch_paderborn.py              # Paderborn mirror (CC BY 4.0): 28 archives, MD5-checked
python scripts/fig9_paderborn_daes.py && python scripts/e7_paderborn_dev.py   # Phase 3b (dev only)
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
  models/wdcnn.py            WDCNN in PyTorch (GPU) + exact AdaBN
  models/wdcnn_jax.py        WDCNN in JAX (CPU), architecturally identical (same init, same AdaBN)
  dsp/daes.py                defect-aligned envelope spectrum (DAES)
  daes_rule.py               training-free DAES comb rule, calibrated on healthy data only
  datasets/paderborn.py      Paderborn loader; the test split is locked (PDM_UNLOCK_TEST)
configs/paderborn_split.json pre-registered Paderborn dev / test / excluded bearings
matlab/verify_phase1.m       independent MATLAB re-computation of Phase 1
scripts/                     experiments and figures (results are JSON lines -> figures)
results/phase1, results/repro, results/repro_torch, results/e3_kernel_sweep, results/phase3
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

* **Reproduction (E1-E3).** Same-domain and cross-load results match or exceed the paper.
* **Noise (E3 vs Table 4, E3b vs Table 5; 8 seeds, PyTorch, `results/e3_kernel_sweep/table.md`).**
  Without adaptation (E3, Table 4) our WDCNN is much less noise-robust than reported at low SNR
  for the wider kernels: at -4 dB, 25.8 % vs 51.75 % for kernel 64 and 29.4 % vs 66.95 % for
  kernel 112. Kernel 16 is within 7 pp of the paper at every SNR. With the BN statistics
  re-estimated on each SNR's noisy test windows (E3b, exact AdaBN, Table 5) we are within 5.2 pp
  of the paper everywhere: kernel 64 gives 87.3 / 93.9 / 97.8 % at -4 / -2 / 0 dB vs
  92.56 / 96.79 / 98.77 %. Much of the reported noise robustness therefore needs AdaBN on the test
  data. The paper itself notes that AdaBN "requires statistical knowledge of the whole test
  data": E3b uses the unlabelled test inputs, so it is not an on-line setting. The JAX
  implementation confirms kernel 64 (cross-check in the same table). No kernel is selected from
  these test numbers.
* **Two implementations agree.** The PyTorch (GPU) and JAX (CPU) WDCNN share one initialiser
  (He normal; the paper does not report one) and exact AdaBN, and GPU training is deterministic,
  so a seed reproduces bit for bit. Cross-check: `results/repro_torch/COMPARISON.md`. Low-SNR E3
  accuracy varies by 5-6 pp between seeds, so noise experiments use 8 seeds (0-7), and noise
  robustness depends on the initialiser.
* **Leakage-free (E4, fault-size split).** WDCNN falls from ~100 % to ~62 %. The training-free
  physics rule reaches ~58 % with the opposite strengths (inner/outer race vs ball). A simple
  fusion reaches ~80 %, but that rule was chosen on these splits, so it is optimistic.
* **Unseen bearings (E5, fan-end SKF 6203, never used in design).** WDCNN 59 %, hybrid 61 %;
  with AdaBN 61.5 % vs 64 %. The gain survives but is small: this is the research problem the
  thesis attacks (learned physics-guided fusion, ball faults).

## Phase 3 — physics-aligned evidence and a second, unseen rig (Paderborn)

* **Development (E6, CWRU fault-size splits only; `results/phase3/e6_dev_summary.md`, `NOTES.md`).**
  The defect-aligned envelope spectrum (DAES) puts a defect's evidence at u = 1, 2, 3 for any
  bearing, speed and sampling rate. A comb rule on it, calibrated on healthy data only, reaches
  77-83 % (healthy / inner / outer). The discriminatively trained harmonic detector fails and is
  kept as a negative result.
* **Paderborn split, pre-registered before any Paderborn result** (`configs/paderborn_split.json`).
  Development: healthy K001-K003; artificial damage KA01, KA03, KA05-KA07, KA09 (outer) and KI01,
  KI03, KI05, KI07, KI08 (inner). Test, locked: healthy K004-K006; real damage KA04, KA15, KA16,
  KA22, KA30 and KI04, KI14, KI16-KI18, KI21. Excluded: KB23, KB24, KB27 (combined damage) and KA08
  (not in the mirror). The test split is read only with `PDM_UNLOCK_TEST=1`. It is set once, for
  the final run, on the project owner's explicit instruction.
* **E7 (dev only; `results/phase3/e7_dev_summary.md`, fig 10, `PADERBORN_DEV_NOTES.md`).** Models
  trained on CWRU only, evaluated on the Paderborn development split. 3-class balanced accuracy
  (chance 33.3 %):
  * DAES comb rule: 34-45 %, depending on the decision interval. It keeps healthy at 99 % but
    misses most artificial faults.
  * Every WDCNN variant: 17-30 %.
  * Hybrids: at most 34 %.
  * fig 9: the expected defect comb is only partly visible (outer race yes, inner race weak). The
    2BSF channel coincides with 4 x shaft speed on this bearing.

  These are development numbers under review; no setting has been changed because of them.
* **E8: why the comb rule fails there, and remedies (dev only; `results/phase3/e8_dev_summary.md`,
  fig 11).**
  * **The comb windows hold interferers.** On the 6203 every comb window contains an integer shaft
    order (`pdm.diagnosability`).
  * **What the healthy rig adds.** It has a speed-independent line family (52.5 Hz harmonics with
    ±5.13 Hz sidebands) and a synchronous motor with f_e = 4 f_r. 2BSF coincides with 4× and cannot
    be separated.
  * **What helps.** Slip-aware tooth intervals, gating of non-separable teeth and per-condition
    calibration (R3 + R4 + R5) raise whole-record balanced accuracy from 46.5 to 62.0 %.
  * **What does not help.** Removing shaft-synchronous content (notch, TSA) does not, and neither
    does a spectral-kurtosis band.
  * **Next.** A frozen configuration is proposed for the single test run.

## Phase 4 — virtual field layer (`docs/architecture.md`, `results/phase4/summary.md`)

Two replayed machines (M1 CWRU 12 kHz, M2 Paderborn dev bearings 64 kHz) with vibration nodes that
publish 0.1-s binary blocks over MQTT QoS 1. M1 has a Modbus TCP drive controller and M2 an OPC UA
one. A gateway checks the blocks (gaps, duplicates, timestamps, latency) and publishes everything
into an ISA-95 Unified Namespace.

Native validation (amqtt broker):
* a 5-min replay arrived bit-exact with no lost block;
* effective sample rate −0.4 ppm, p99 latency 2.0 ms;
* 64 simultaneous 64 kHz nodes ran in real time (the limit was not reached).

Docker Compose with Mosquitto 2 and password authentication (`docker compose up --build`;
`results/phase4/docker_check.md`), 120 s checked from the host:
* anonymous and wrong-password connections are refused;
* 1200 blocks per node arrived bit-exact, with no gap, duplicate or reordering;
* gateway latency p99 1.4 ms (M1) and 1.0 ms (M2), no lost block;
* Modbus 1597 good reads / 0 bad, 4954 OPC UA data changes, every drive tag on the UNS.

| Phase | Content | Status |
|---|---|---|
| 1 | Signal processing core verified against bearing kinematics | done |
| 2 | WDCNN reproduction (E1-E3b), leakage-free evaluation, first hybrid, unseen-bearing test | done |
| 3a | DAES representation, harmonic detector ablation, decision interval (CWRU dev only) | done |
| 3b | Paderborn: data, locked test split, E7 and E8 on the dev split, frozen test configuration proposed | dev results in, awaiting review |
| 3c | Final Paderborn test run (once, on the project owner's instruction) | |
| 4 | Virtual field layer: emulators, Modbus TCP, OPC UA, MQTT gateway (Docker) | native and Docker runs validated |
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
