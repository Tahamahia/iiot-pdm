# Project brief for coding agents

EE599 graduation project (University of Tripoli, Electrical & Electronic Engineering).
Student: Muhannad Shanqir. Supervisor: Dr. Ramadan Al-Tuwaibi.
Approved title: *A Virtual Industrial IoT Platform for Predictive Maintenance of Rotating
Machinery Using Vibration Analysis and Edge Machine Learning.*

## Research framing (do not drift from this)

* **Base paper 1 (model):** W. Zhang, G. Peng, C. Li, Y. Chen, Z. Zhang, "A New Deep Learning Model
  for Fault Diagnosis with Good Anti-Noise and Domain Adaptation Ability on Raw Vibration Signals,"
  *Sensors* 17(2):425, 2017 (WDCNN).
* **Base paper 2 (evaluation):** J. Hendriks, P. Dumond, D. A. Knox, "Towards better benchmarking using
  the CWRU bearing fault dataset," *Mechanical Systems and Signal Processing* 169:108732, 2022.
  Splitting CWRU by fault size (different physical bearings in train and test) removes the leakage
  that inflates most published accuracies.
* **Physics reference:** W. A. Smith, R. B. Randall, "Rolling element bearing diagnostics using the
  Case Western Reserve University data: A benchmark study," *MSSP* 64-65:100-131, 2015.
* **Contributions we are building:**
  1. Faithful reproduction of WDCNN, then a leakage-free re-evaluation (fault-size split).
  2. A physics-guided hybrid: bearing-kinematics evidence (envelope analysis at BPFO/BPFI/2BSF)
     combined with WDCNN, with explainable decisions.
  3. Deployment of the model at the edge of a virtual IIoT chain (sensor emulator -> Modbus TCP /
     OPC UA -> MQTT -> edge inference -> InfluxDB -> Grafana) and robustness to network impairments.
  4. Independent verification of the signal processing in MATLAB (`matlab/verify_phase1.m`).

## Non-negotiable rules

* **No test-set tuning.** Thresholds, hyper-parameters and fusion rules are chosen on training or
  validation data only. If a choice was informed by test results, say so in code comments and in
  results files, and confirm it on data that played no part in the choice.
* **No leakage.** Never put windows from the same recording in both train and test unless the
  experiment is explicitly the base paper's own protocol (E1-E3), and label such results as such.
* **Healthy baseline is 48 kHz in CWRU.** Always resample it to 12 kHz (`target_fs=12000`); never feed
  48 kHz healthy windows next to 12 kHz faulty ones.
* **Reproducibility.** Every run takes explicit seeds; report mean ± sd over >= 3 seeds, and over
  8 seeds (0-7) for noise experiments (low-SNR seed SD is 5-6 pp); append raw results as JSON
  lines under `results/`; figures are generated only from those files.
* **Paderborn test split is locked.** `configs/paderborn_split.json` fixes the dev / test /
  excluded bearings (pre-registered in `results/phase3/NOTES.md`). `pdm.datasets.paderborn` loads
  the test split only when `PDM_UNLOCK_TEST=1`. Never set it, not even in a test, except for the
  single final run, and only on the project owner's explicit instruction. Every model and setting
  is chosen on the dev split.
* After Phase 3c, the test split may be loaded only for analyses written to results/phase3c/exploratory/, each file headed EXPLORATORY; reported numbers never change.
* **Two implementations of WDCNN** exist (`models/wdcnn.py` PyTorch for GPU, `models/wdcnn_jax.py`
  JAX for CPU). Keep them architecturally identical, including the initialiser (He normal, zero
  biases) and AdaBN: exact population statistics of the whole unlabelled target set, layer by
  layer, independent of batch size (`tests/test_adabn.py`). Results must agree within seed
  variance (`scripts/compare_backends.py`). PyTorch training runs in deterministic mode
  (`train.enable_determinism`): same seed, same result.
* Explain every new equation in a docstring: what it computes, not just its formula.
* Never claim a result in text that is not in a results file produced by code in this repo.

## Commands

```bash
pip install -e ".[dev]"            # plus: torch (GPU build) or "jax[cpu]"
python scripts/fetch_cwru.py        # CWRU data -> data/cwru (junction on Windows, symlink elsewhere)
python -I scripts/cwru_mirror_check.py --official-dir <empty dir>   # mirror vs official CWRU files (DATA_SOURCES.md)
pytest                              # unit tests must pass before any experiment
python scripts/phase1_verify.py     # Phase 1: envelope analysis vs bearing theory
python scripts/phase1_figures.py
python scripts/repro_wdcnn.py --exp E4 E2 E1 E3 --seeds 0 1 2 --backend torch
python scripts/e4_leakage_free.py --backend torch
python scripts/repro_figures.py
python scripts/repro_wdcnn.py --exp E1 E3 E3b --seeds 0 1 2 3 4 5 6 7 --backend torch   # noise: 8 seeds
python scripts/e6_daes_dev.py                       # Phase 3a, CWRU dev only
python scripts/fetch_paderborn.py                   # Paderborn (28 archives, MD5-checked) -> data/paderborn
python scripts/fig9_paderborn_daes.py; python scripts/e7_paderborn_dev.py   # Phase 3b, Paderborn dev only
python scripts/e8_peak_census.py; python scripts/e8_remedies.py; python scripts/e8_e5_recheck.py   # E8, dev only
python scripts/e9_p2_dev_cv.py                      # P2 (Amendment 1): bearing-grouped CV on Paderborn dev
python scripts/e10_p1_dev.py; python scripts/e10_candidates.py   # Amendment 2: LOHBO dev reference, candidates
python scripts/e10_freeze.py                        # writes configs/final_test_v1.json (dev only)
python scripts/final_test.py --dry-run-dev          # must reproduce the dev reference; never touches test
python scripts/final_test_subsets.py --dry-run-dev  # Amendment 3 S1 / S2 mechanics on the dry-run output
python scripts/e10_geometry.py                      # physics note (dev only): peak offsets, gating margins
python scripts/post_test_exploratory.py --md-only   # EXPLORATORY post-3c report + figure from its jsonl (full run: owner-authorized PDM_UNLOCK_TEST=1)
pip install -e ".[field]"; python scripts/phase4_validate.py   # Phase 4, native (amqtt broker)
docker compose up --build                           # Phase 4 with Mosquitto (needs .env, see .env.example)
python scripts/phase4_docker_check.py               # checks the running stack from the host (120 s)
```

MATLAB (R2018a+, Signal Processing Toolbox; Predictive Maintenance Toolbox optional):
`cd matlab; T = verify_phase1();` after `phase1_verify.py` has produced `results/phase1/records.csv`.

## Status

| Phase | Content | State |
|---|---|---|
| 1 | Envelope analysis core verified against bearing kinematics on real CWRU data | done |
| 2 | WDCNN reproduction (E1-E3b) and leakage-free evaluation (E4), first hybrid | done |
| 2b | Unseen bearings: CWRU fan end (SKF 6203, E5) | done |
| 3a | DAES, harmonic-detector ablation, decision interval (E6, CWRU dev only) | done |
| 3b | Paderborn data, locked test split, E7 on the dev split; E8 interference diagnosis and remedies (R3+R4+R5); P2 (Amendment 1); E10 verification and Amendment 2: LOHBO dev reference P1 62.0 % [49.1, 75.6], candidates C1-C5 and C4 rejected by the pre-set rule, pipeline frozen in `configs/final_test_v1.json`, dry run reproduces the dev reference (`results/phase3/BRAIN_CLOSE.md`) | closed |
| 3c | Final Paderborn test run: `PDM_UNLOCK_TEST=1 python scripts/final_test.py`, once, on the owner's explicit instruction | done (2026-12-05), see results/phase3c/final_test.md |
| 3d | Learned fusion (physics evidence as network input), ablations, explainability | folded into P2 (LogReg on DAES evidence; ensemble C4 rejected) |
| 4 | Virtual field layer: emulators, Modbus TCP, OPC UA, MQTT gateway (Docker); `docs/architecture.md`, `results/phase4/summary.md` | native run and Docker Compose run (Mosquitto 2, password auth; `results/phase4/docker_check.md`) validated |
| 5 | Edge inference service, InfluxDB, Grafana SCADA dashboard, alarms | paused until 3c is done |
| 6 | Network-impairment study (tc netem): latency, packet loss -> accuracy | |
| 7 | Thesis | |
