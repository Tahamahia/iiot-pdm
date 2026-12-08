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

## Amendment 2 (2026-12-04): P1 reporting, the honest dev reference, and the last candidates

Written after E10 Part 1 (`e10_*.md`) and **before any Part 2 or Part 3 number was computed**. The
test split is still locked. Nothing below was informed by test data.

**Reason.** E8 scores the dev healthy class on measurements 13–20 of the same three bearings whose
measurements 1–12 set the calibration (`e8_dev_summary.md`). A new healthy bearing is never seen
that way. In P2 the held-out healthy bearing K002 was classified correctly 0 % of the time
(`e10_k002.md`). The 62.0 % dev figure therefore says nothing about healthy bearings the rule has
never seen, which is exactly what the test split (K004–K006) contains.

### (a) P1 primary (unchanged rule, reporting fixed)

* Calibrate on K001–K003, measurements 1–12, as pre-registered. That fixes the census lines, the
  gate table and the per-condition mean / SD / threshold.
* Evaluate on **every** test record: K004–K006 all 20 measurements, and all faulty test records.
* This is the headline number of the final run.

### (b) P1 secondary: per-bearing commissioning

* Calibrate on K004–K006, measurements 1–12. This recomputes only the per-condition mean / SD /
  threshold, with the frozen recipe.
* The census lines, gate table, geometry, s_max / ε and gate speeds stay frozen from dev.
* Evaluate on K004–K006 measurements 13–20, plus all faulty test records.
* It is labelled **"uses the knowledge that K004–K006 are healthy"**.
* It is always reported after the primary, never instead of it.

### (c) Dev reference and candidates

#### Dev reference: leave one healthy bearing out (LOHBO)

The dev reference mirrors (a).

* **Folds.** For each held-out healthy bearing h in K001, K002, K003, the calibration set is the
  other two healthy bearings, measurements 1–12 (96 records). From this set, and from it only, the
  fold computes:
  * the census and its fixed lines;
  * the gate speeds (mean record speed per condition);
  * the gate table;
  * the per-condition calibration.
* **Evaluation.**
  * The held-out bearing h: all 20 measurements (80 records).
  * Every faulty dev bearing (KA01, KA03, KA05, KA06, KA07, KA09, KI01, KI03, KI05, KI07, KI08):
    all 20 measurements in every fold.
* **Metrics.**
  * Per-bearing accuracy. A faulty bearing's accuracy is its mean over the 3 folds.
  * Recall per class = mean per-bearing accuracy of the class.
  * Balanced accuracy = mean of the three recalls.
  * Also reported: held-out healthy recall per bearing, and recall per condition.
  * 95 % bearing-bootstrap interval, as in `e10_close.py`: 20 000 resamples, seed 0, bearings
    resampled within class.
* **Analogue of (b)**, reported second: E8's protocol, i.e. calibrate on K001–K003 measurements 1–12
  and evaluate on measurements 13–20 plus all faulty records.
* `scripts/final_test.py --dry-run-dev` runs the same code with dev bearings in place of test
  bearings and must reproduce both numbers exactly.
* **Gate speeds of the frozen configuration:** the mean speed of the dev calibration records
  (K001–K003, measurements 1–12) per condition, never a test speed.

#### Candidates (dev only, scored under LOHBO)

All other settings are the incumbent's, R3 + R4 + R5.

* **C1, cross-bearing threshold** (`pdm.p1.calibrate(method="C1")`).
  * Standardise with the mean / SD of all calibration records of the fold.
  * Threshold = 99th percentile of the max z of each calibration bearing's records, standardised
    with the mean / SD of the other calibration bearing(s) (out-of-bearing scores).
  * Computed inside each LOHBO fold from that fold's calibration bearings only.
* **C2, contact-angle-corrected tooth centres.**
  * Defect orders of the 6203 with D = 28.55 mm at α_eff = 8.48°. α_eff is the mean of the angles
    that explain the median CWRU drive-end outer- and inner-race offsets (`e10_close.md`; CWRU only).
  * s_max′ = 0.00118, ε′ = 0.00469: the P5 / P95 of the CWRU residual offsets after the same
    correction (`pdm.p1.slip_window(alpha_eff)`).
  * The gate table is recomputed with the corrected orders and window.
* **C5, documented geometry** (added after the E10 / 1.2 finding, before any Part 2–3 number).
  * Pitch diameter from the dataset's bearing documentation (`e10_bearing_metadata.json`), contact
    angle 0, incumbent s_max / ε.
  * 29.05 mm for IBU / MTK bearings; 28.55 mm for FAG bearings.
  * Gates are computed per geometry; calibration is unchanged in form.
  * On dev every bearing is IBU / MTK, so dev scores only the 29.05 mm branch. On test the FAG
    bearings (KA04, KA15, KI16, KI21) use the 28.55 mm branch, whose gate table is the incumbent's.
  * The manufacturer is installation metadata, not a label.
  * C5 is the owner's to strike before it is run. If struck, the rows are reported and marked
    "struck".
* **Combinations:** C1 + C2 and C1 + C5. C2 and C5 are rival explanations of the same BPFO offset
  (`e10_close.md` §3) and are not combined.
* **C3, pre-declared secondary metric.** No method change, so nothing is adopted or rejected.
  * Groups of 5 consecutive measurements (1–5, 6–10, 11–15, 16–20) per bearing and condition.
  * A group is detected if the median of its records' max z exceeds the threshold.
  * Its class is the channel with the largest median z (`pdm.p1.group_decisions`).
  * Reported for the primary protocol only: LOHBO on dev, (a) on test.
* **C4, P2 ensemble.**
  * Per held-out record: equal-weight mean of the LogReg_DAES class probabilities and the WDCNN
    record probability. The WDCNN record probability is the mean window softmax, averaged over
    seeds 0–2.
  * Prediction = argmax.
  * Scored by the CV mean of per-fold balanced accuracy over the 3 P2 folds, from
    `e10_p2_records.jsonl`.

#### Adoption rule (fixed now; nothing else is tuned)

* A P1 candidate (C1, C2, C5, C1 + C2, C1 + C5) replaces the incumbent only if, under LOHBO, either:
  * its balanced accuracy is higher by **more than 1 pp**; or
  * it raises held-out healthy recall by **at least 5 pp** while losing **at most 1 pp** of
    balanced accuracy.
* If several qualify, take the highest LOHBO balanced accuracy; on a tie (within 0.1 pp), take
  fewer changes.
* C4 is adopted only if its CV mean beats the better single P2 model (by CV mean) by more than 1 pp.
* Every candidate is reported, adopted or not, with its E8-protocol score next to it.
* After this, `configs/final_test_v1.json` freezes the result.

## Amendment 3 (2026-12-05): pre-declared subset analyses and known limitations (before the test)

Written before the final test run. The test split is still locked and `PDM_UNLOCK_TEST` has never
been set. Nothing here changes the frozen method: `configs/final_test_v1.json` and every file it
hashes stay as they are, and the headline stays the P1 primary result of Amendment 2. The subset
analyses are computed after the run, from `results/phase3c/final_test.jsonl`, by
`scripts/final_test_subsets.py` (committed before the GO, not changed after it), and are reported
after the primary.

### S1, pre-declared secondary analysis: by manufacturer

* Groups, from the dataset's bearing documentation (installation metadata, not labels;
  `results/phase3/e10_bearing_metadata.json`):
  * FAG: KA04, KA15 (outer), KI16, KI21 (inner);
  * IBU / MTK: every other faulty test bearing (KA16, KA22, KA30; KI04, KI14, KI17, KI18).
* Reason: the dev split has no FAG bearing, and the documentation gives FAG a pitch diameter of
  28.55 mm against 29.05 mm for IBU / MTK. All three healthy test bearings (K004–K006) are IBU.
* Per group G:
  * inner recall_G and outer recall_G = mean per-bearing accuracy over G's inner / outer bearings;
  * balanced accuracy_G = mean of (healthy recall of all healthy test bearings, inner recall_G,
    outer recall_G): the healthy recall is shared by both groups.
* 95 % bearing-bootstrap interval as in the frozen reporting (20 000 resamples, seed 0, bearings
  resampled within class) over the healthy bearings plus G's faulty bearings.

### S2, pre-declared sensitivity analysis: without the multiple-damage bearings

* The primary metrics (balanced accuracy, recall per class, bootstrap interval) recomputed without
  KI04 and KI14, whose fact sheets also list an outer-race damage (true class kept as inner in the
  primary, as pre-registered).

Both S1 and S2 are computed for P1 primary, P1 secondary, P2 LogReg_DAES and P2 WDCNN (seeds
pooled for the interval, per-seed balanced accuracy alongside), from the per-bearing accuracies
in the final run's jsonl.

### Known limitations, recorded before the test

* (a) The frozen geometry uses D = 28.55 mm (contact angle 0) for every bearing, although the
  documentation gives 29.05 mm for IBU / MTK (C5 tested this on dev and was rejected).
* (b) The R4 separability check (`pdm.diagnosability.assess`) compares interferers with the tooth
  window ± one bin (1/T), not with the Hann main lobe (± 2 bins). An interferer 1–2 bins outside
  the window can still leak into it.
* (c) Any post-test analysis of (a) or (b) is labelled exploratory and cannot change the reported
  primary, secondary, S1 or S2 numbers.

## Phase 3c execution record (2026-12-05)

Written after the final run, from the agent session that executed it. Documentation only: nothing
here changes a reported number, the frozen config or any frozen file.

### First attempt (aborted; nothing written or scored)

* Command: `PDM_UNLOCK_TEST=1 python scripts/final_test.py` (`.venv` interpreter), started
  2026-12-05 22:11:54, HEAD 97ad131.
* How far it got (its stdout; `final_test.py` keeps the log in memory and writes nothing before
  every result is computed):
  ```
  [2026-12-05 22:11:54] FINAL TEST; config configs\final_test_v1.json (8ea89eb93201)
  [2026-12-05 22:11:54] preflight ok: 14 sources, 4 models, clean tree, HEAD 97ad131, code commit 84e370a
  [2026-12-05 22:13:52] P1 features of 1120 dev records
  [2026-12-05 22:13:52] P1 model recomputed from 144 dev calibration records equals the frozen config: {'fixed_lines_hz': True, 'gate_rpm': True, 'gates': True, 'calibration': True}
  ```
  It then failed while loading the test split, before any test feature, prediction or score:
  ```
  Traceback (most recent call last):
    File "...\iiot-pdm\scripts\final_test.py", line 302, in <module>
      main()
      ~~~~^^
    File "...\iiot-pdm\scripts\final_test.py", line 249, in main
      test = P.load("test", root=a.data, side=("speed",))
    File "...\iiot-pdm\src\pdm\datasets\paderborn.py", line 85, in load
      extra = {k: (z[k].astype(np.float32), float(z[f"{k}_fs"])) for k in names}
                   ~^^^
    File "C:\Python313\Lib\site-packages\numpy\lib\_npyio_impl.py", line 261, in __getitem__
      raise KeyError(f"{key} is not a file in the archive")
  KeyError: 'speed is not a file in the archive'
  ```
  (exit code 1; `PDM_UNLOCK_TEST` was removed afterwards.)
* Nothing was written: `results/phase3c/` did not exist after the crash, no `final_test.jsonl`,
  `.md` or `.log` was produced, and no test record was classified or scored. The attempt was not
  repeated until the owner decided.

### Cause and remedy (owner-authorized)

* The 14 test bearings' cached `.npz` files (`data/paderborn/<bearing>/`, git-ignored) were in the
  old cache format (v1: vibration only). The dev bearings had been re-converted to v2 (vibration
  plus side channels such as `speed`) during E8; the test bearings had not, because the test
  split was locked and never loaded.
* The owner authorized re-converting them to v2 with the same converter used for dev:
  `python scripts/fetch_paderborn.py --only K004 K005 K006 KA04 KA15 KA16 KA22 KA30 KI04 KI14 KI16 KI17 KI18 KI21 --jobs 1 --md5-log <scratch copy>`.
  Every bearing: v2, 80 of 80 measurements converted.
* The MD5 checksums of the raw archives were unchanged (identical to the pre-registered values),
  and `results/phase3/paderborn_md5.log` was not modified (the converter's MD5 log was written to a
  scratch copy and compared: identical). No source, script, config or model was changed.

### The single complete run

* 2026-12-05 22:32:29 – 22:37:25 (runtime 4.9 min), HEAD 97ad131.
* Preflight passed: `preflight ok: 14 sources, 4 models, clean tree, HEAD 97ad131, code commit 84e370a`.
* The frozen P1 model recomputed from the dev calibration records equalled the config (all True);
  1120 test records; P2 on 25808 WDCNN windows; no WARNING or ERROR line in the log or output.
* Outputs committed unchanged in 4ed10df (`results/phase3c/final_test.{jsonl,log,md}` and
  `final_test_subsets.{jsonl,md}`); `PDM_UNLOCK_TEST` was removed after the run.

### Rounding note

* P1 secondary outer recall is shown as 49.3 % in `results/phase3c/final_test.md` and 49.2 % in
  `results/phase3c/final_test_subsets.md`. Both are the same value, 49.25 %, on a rounding
  boundary: `final_test.jsonl` stores `49.25000000000001` (mean computed with `np.mean`), the
  subset script obtains `49.25` (mean computed as sum / count). Neither file is changed; the
  stored value is the reference.
