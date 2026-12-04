# E10 / 1.4: fresh-eyes code audit and responses

**Auditor.** A subagent with no project history. It was given only the specification:
* the "Proposed frozen configuration" section of `e8_dev_summary.md`;
* `NOTES.md`;
* the E9 description (docstring of `scripts/e9_p2_dev_cv.py`).

**Scope.** It audited this code: `src/pdm/dsp/daes.py`, `src/pdm/dsp/remedies.py`, `src/pdm/diagnosability.py`, `src/pdm/datasets/paderborn.py`, `scripts/e8_remedies.py`, `scripts/e9_p2_dev_cv.py`, and what they import.

**Constraints.** It did not read any results file or any data. `PDM_UNLOCK_TEST` was never set. It could run snippets on synthetic arrays.

**Disclosure.** The harness put `CLAUDE.md` into its context automatically. It reported that it did not use it.

Findings are listed in the auditor's order, most severe first. The response to each follows it.

| # | Severity | Finding (auditor) | Response | Status |
|---|---|---|---|---|
| 1 | medium, confirmed | **Wrong units for Δ on the R1b + R3 path** (`e8_remedies.py`, `remedies.tooth_evidence`). On the angle-domain path the axis is already in orders (f_r = 1), but T was passed in seconds, so the tooth half-width Δ = 1/(T f_r) was 1/f_r times too wide (25× at 1500 rpm). This affects the 32 R1b × R3 variants of the 128. | **Accepted, fixed.** T·f_r (revolutions) is now passed on the R1b path, and E8 was re-run (`e8_remedies.md/.jsonl`). The 96 non-R1b rows are identical. The 32 R1b + R3 rows changed; the best is R1b + R3 + R4 + R5, from 51.1 to 61.0 %. The selection is unchanged: R3 + R4 + R5, 62.0 %. The nested selection (`e10_close.md`) is computed for both runs. An erratum is added to `e8_dev_summary.md`. | fixed |
| 2 | medium | **The spec names `scripts/e8_remedies.py` as the test code, but it cannot run the frozen configuration on the test split.** It hard-codes the dev split and recomputes the fixed lines and s_max / ε from files. The records that set the gate speed are not stated. | **Accepted.** Part 4 adds `configs/final_test_v1.json`, which pins every number: the 27 lines, s_max, ε, the gate table, and the calibration per condition. Part 4 also adds `scripts/final_test.py`, which checks the recomputed calibration against the frozen numbers. The gate speed is the mean speed of the dev calibration records per condition, never a test speed (Amendment 2). | addressed in Part 4 |
| 3 | low | **The A2 census uses all 20 healthy measurements**, including evaluation records 13–20, for f_e / f_r = 4 and the switching frequency. The R2 lines correctly use measurements 1–12 only. | **Accepted as a documented caveat.** f_e multiples 1–6 are shaft orders 4–24, which are already interferers (integer orders 1–30), so the frozen gates do not depend on them. The switching frequency affects only R6, which was rejected. Under LOHBO (Part 2) the census is recomputed from each fold's calibration records only. | no effect on the frozen rule |
| 4 | low, confirmed | **Single-precision pre-whitening FFT** on the raw path: numpy 2 keeps float32. | **Confirmed independently by MATLAB** (`e10_matlab.md`): float32 changes the tooth evidence by up to 0.0016. A second, smaller source is the whitened DC bin, which is numerically zero, up to 0.00036. Decisions are unaffected: 100 % agreement, smallest margin 0.032 against a max-z difference of at most 0.007. The frozen pipeline keeps float32 input, as on dev. | documented |
| 5 | low | **The sampling rate is hard-coded and not asserted** in `e8_remedies.py` and `e9_p2_dev_cv.py`. | **Accepted.** Asserts added to both. `pdm.p1` and `final_test.py` assert 64 kHz as well. Outputs are unchanged. | fixed |
| 6 | low | **Weak fold-disjointness check** in E9. The current folds are disjoint. | **Accepted.** An explicit disjointness assert was added. The folds are unchanged. | fixed |
| 7 | low, comparability | **P2 and P1/E8 score different healthy records.** P2 evaluates the held-out healthy bearing on all 20 measurements; P1/E8 use measurements 13–20. | **Accepted.** The P1 dev reference of Part 2 (LOHBO) also evaluates every measurement of the held-out healthy bearing, so P1 and P2 become comparable. | addressed in Part 2 |
| 8 | low, unverified | **`tsa_residual` when the speed channel ends before the vibration:** θ is held constant at the end, which breaks the inverse interpolation. | **Confirmed by the data audit** (`e10_data_audit.md`): 60 dev records have vibration longer than 4.05 s while the speed channel is 4.00 s. R1b is therefore unreliable on those records. R1b is not part of any adopted pipeline. | documented (R1b only) |
| 9 | low, informational | **Some "fixed in Hz" lines may be shaft-order coincidences**, e.g. multiples of 75 Hz. | **Checked.** Of the 27 lines, only 299.80 Hz is an integer order at both speeds (12× at 1500 rpm, 20× at 900 rpm). Integer orders are interferers anyway, so the gates do not change. | no effect |
| 10 | design risk | **The R3 tooth is narrow** (s_max = 0.28 %): a defect slipping more than about 0.3 % plus one bin is missed. The comb window is skewed upward. | **Acknowledged.** It is the stated design choice of E8. Where the tooth centre should be is examined by the pre-declared candidates C2 (contact angle) and C5 (documented geometry), and their effect is measured under LOHBO. | examined in Part 3 |

**Checked and found correct by the auditor:**
* file parsing and calibration / evaluation indices (measurements 1–12 / 13–20);
* the test lock;
* use of speed (per record for evidence, condition mean for gates);
* the spectrum pipeline (FFT length, median band);
* exactness of the comb path (6e−8);
* the R3 interval and clipping, gating, and the decision rule (population SD, numpy linear percentile, strict ">", class mapping);
* the R5 calibration on calibration records only;
* scoring;
* P2: disjoint folds, scaler fitted on the training folds only, class balancing inside the training folds, no early stopping or AdaBN on held-out data;
* the 6203 orders for D = 28.55 mm.

## Findings of this round outside the auditor's scope

* **Geometry** (1.2, `e10_bearing_metadata.md`): the dataset's own bearing profiles give pitch diameter 29.05 mm for every IBU and MTK bearing, which includes all 14 dev bearings. 28.55 mm applies only to the FAG bearings: KA04, KA15, KI16 and KI21 in the test split, and KB24. The project has used 28.55 mm everywhere. In the paper, 28.55 mm appears only in the example column of Table 1, which describes KB24.
  * At contact angle 0, 29.05 mm moves BPFO by +0.53 %, BPFI by −0.33 % and 2BSF by +1.96 %. 2BSF would then no longer coincide with 4×.
  * This was found before any Part 2–3 number was computed. It is declared as candidate C5 in Amendment 2 and is subject to the same adoption rule. It is not applied silently.
* **DC bin of the pre-whitening** (1.3): X[0] is rounding noise after mean removal, so its whitened value is arbitrary. The effect is at most 0.00036 on the evidence. The specification is kept unchanged.
