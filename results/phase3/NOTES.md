# Phase 3a notes: development results and the pre-registered test protocol

## What was tried (CWRU drive-end fault-size splits = development set only)

1. **Shared Harmonic Detector (SHD), trained discriminatively** on the defect-aligned envelope
   spectrum (DAES): 50.1 ± 13.6 % (4 classes), healthy recall only 55 %. Unshared detectors: 39.3 %.
   *Why it fails:* the healthy/faulty boundary is learned from one fault size; weaker faults of
   another size fall on the wrong side. Kept as a documented negative result (ablation).
2. **Same DAES, no training, detection calibrated on healthy training windows only**
   (99th percentile of per-channel z-scores), typing by the strongest channel:
   59.9 % at 0.17 s, 68.9 % at 1.0 s (4 classes); 77.0 % → 83.3 % (healthy/inner/outer).
3. **Decision interval.** WDCNN does not improve when its window predictions are voted over
   longer intervals (61.4-61.8 % at every interval): its errors on unseen specimens are
   systematic, not random. Physics evidence integrated over a longer interval improves
   (inner-race recall 69 % → 100 % at 1.0 s; ball 9 % → 26 %).
4. Caveats: at 1.0 s there are only 36 healthy test windows, and healthy recall drops to 83 %
   (fewer calibration windows). OR014@6 shows no BPFO evidence at all (consistent with
   Smith & Randall 2015), which caps outer-race recall at about 67 % on these splits.

Design principle adopted for Phase 3: **calibrate detection on a healthy baseline of the target
machine (commissioning data, no fault labels); use physics-aligned evidence for typing; use the
learned model where physics is blind (ball faults).**

## Pre-registered evaluation protocol (fixed before any Paderborn result is seen)

Training data: CWRU drive end only. No Paderborn labels are ever used for training.

| Set | Paderborn bearings | Use |
|---|---|---|
| Dev healthy | K001, K002, K003 | commissioning baseline for calibration; dev evaluation |
| Dev faulty (artificial) | OR: KA01, KA03, KA05, KA06, KA07, KA09; IR: KI01, KI03, KI05, KI07, KI08 | model and setting selection |
| **Test healthy (locked)** | K004, K005, K006 | final evaluation, run once |
| **Test faulty (locked, real damage)** | OR: KA04, KA15, KA16, KA22, KA30; IR: KI04, KI14, KI16, KI17, KI18, KI21 | final evaluation, run once |
| Excluded | KB23, KB24, KB27 (combined IR+OR); KA08 (not in the Zenodo mirror) | reported separately if at all |

All four operating conditions are used (N15_M07_F10, N09_M07_F10, N15_M01_F10, N15_M07_F04).
Bearing 6203: 8 balls, ball diameter 6.75 mm, pitch diameter 28.55 mm, contact angle 0
(Lessmeier et al. 2016). Vibration channel, 64 kHz. Shaft speed from the measured speed channel.

Primary metric: 3-class balanced accuracy (healthy / inner / outer), reported per operating
condition and per bearing. Reference point (different protocol, within Paderborn): Lessmeier et
al. 2016 trained on artificial and tested on real damages with vibration features: 62.3-65.9 %
for single classifiers, 75.0 % for their ensemble (operating setting 0 only).

## Amendment 1 (2026-12-04): protocol P2, training on the Paderborn dev split

**Reason.** E7 (`e7_dev_summary.md`) showed that zero-shot transfer fails on the dev split. Every
CWRU-trained WDCNN variant is at or below chance (16.5-29.7 % balanced accuracy). The DAES comb
rule reaches 43.1 % at 1.0 s, and 62.0 % on whole records with the E8 remedies
(`e8_dev_summary.md`).

**Change.** A second protocol is added. P1, the pre-registered zero-shot protocol above, stays the
**primary** result and is not altered. P2 trains on labelled dev data and is reported separately as
a secondary result.

* **P2 training data:** the dev split only. Healthy K001-K003; artificial damage KA01, KA03, KA05,
  KA06, KA07, KA09 (outer race) and KI01, KI03, KI05, KI07, KI08 (inner race).
* **P2 model selection:** bearing-grouped 3-fold cross-validation on dev. The folds were fixed
  before any P2 training (`configs/paderborn_p2_folds.json`). Each fold holds out 1 healthy,
  2 outer-race and 1-2 inner-race bearings. Classes are balanced by loss weights or sampling.
* **P2 models:**
  * (i) WDCNN with E7's input (12 kHz after resampling, 2048-sample windows), seeds 0, 1 and 2;
  * (ii) multinomial logistic regression on per-channel, per-harmonic DAES evidence from the E8
    pipeline (explainable).
* **P2 reporting:** CV mean ± SD. The final P2 models are trained on all of dev and frozen.
* **P2 test:** the locked test split, once, in the same single final run as P1, on the project
  owner's explicit instruction. The test split is not touched before then.
