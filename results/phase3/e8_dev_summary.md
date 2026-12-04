# E8 (Phase 3b, dev split only): why the DAES comb rule fails on Paderborn, and what fixes it

The test split was never loaded and `PDM_UNLOCK_TEST` was not set. Every number below is copied
from a results file produced by code in this repo:

| Part | Script | Results |
|---|---|---|
| A1 | `src/pdm/diagnosability.py` | `tests/test_diagnosability.py` (7 tests) |
| A2 | `scripts/e8_peak_census.py` | `e8_peak_census.md`, `e8_peak_census.jsonl`, `fig11_comb_windows_census.png/.pdf` |
| A3 | `scripts/e8_remedies.py`, `src/pdm/dsp/remedies.py` | `e8_remedies.md` (all 128 variants), `e8_remedies.jsonl` |
| A4 | `scripts/e8_e5_recheck.py` | `e8_e5_recheck.md`, `e8_e5_recheck.jsonl` |

## A1: the comb windows hold shaft harmonics (review numbers verified in code)

The comb rule searches ±(1+h) cells around u = h. Relative to the tooth centre that is
−6.25…+9.38 % (h = 1), −4.69…+6.25 % (h = 2) and −4.17…+5.21 % (h = 3).

Nearest integer shaft order to each defect order (the same relative offset at every h):

| Bearing | BPFI | BPFO | 2BSF |
|---|---|---|---|
| Paderborn 6203 | +1.10 % | −1.78 % | +0.17 % |
| CWRU fan end 6203 | +1.07 % | −1.74 % | +0.31 % |

* **6203:** all 9 windows contain an integer shaft order.
* **6205:** the h = 1 windows of BPFI and BPFO contain none (nearest 7.7 % and 11.6 % away); the
  other 7 windows do.
* **K001's 100, 200 and 300 Hz lines:**
  * at 1499.6 rpm they are 4.001, 8.002 and 12.003 orders, inside the 2BSF windows h = 1..3;
  * at 899.8 rpm they fall in no window.
* **Inner-race sidebands:**
  * BPFI − f_r = 3.946 orders falls in the 2BSF h = 1 window;
  * BPFI − 2 f_r = 2.946 orders falls in the BPFO h = 1 window.
* **Separability** (`assess`), with T = 4 s, s_max = 0.28 % and ε = 0.56 % (from A3):
  * 2BSF never separates from 4×, 8× and 12× on the 6203.
  * At 0.17 s (one bin = 0.2 orders), no tooth of the CWRU 6203 separates.

## A2: what the healthy envelope spectrum contains (K001–K003, 240 whole records)

| Condition | speed mean (rpm) | speed SD within record (rpm) | f_e (Hz) | f_e / f_r | switching, current (Hz) | vibration at the switching frequency (dB over local median) |
|---|---|---|---|---|---|---|
| N15_M07_F10 | 1499.61 | 0.53 | 99.97 | 4.000 | 15987 | 0.6 |
| N09_M07_F10 | 899.74 | 0.40 | 59.98 | 4.000 | 15987 | 0.6 |
| N15_M01_F10 | 1499.59 | 0.58 | 99.97 | 4.000 | 15987 | 0.6 |
| N15_M07_F04 | 1499.60 | 0.74 | 99.97 | 4.000 | 15987 | 0.8 |

Recurring peaks (≥ 10 dB, in ≥ 50 % of records) inside the comb windows, by class:

| Condition | shaft order (count / mean dB) | fixed Hz | f_e multiple | other |
|---|---|---|---|---|
| N15_M07_F10 | 3 / 24.2 | 15 / 20.1 | 0 | 5 / 14.9 |
| N09_M07_F10 | 3 / 13.5 | 5 / 18.6 | 0 | 7 / 13.7 |
| N15_M01_F10 | 3 / 24.5 | 15 / 20.4 | 0 | 5 / 14.4 |
| N15_M07_F04 | 3 / 24.6 | 15 / 20.2 | 0 | 5 / 14.5 |

(Class priority when labels overlap: shaft order, then fixed Hz, then f_e multiple. The full peak
lists with every label are in `e8_peak_census.md`.)

### Findings

* **The motor is synchronous with 4 pole pairs.** f_e / f_r = 4.000 (SD ≤ 0.001), so multiples of
  f_e coincide with shaft orders 4, 8, 12, …, the orders that sit on 2BSF. Frequency alone
  cannot separate electrical from mechanical content at these lines.
* **The strongest healthy lines are fixed in Hz and are not shaft-synchronous.**
  * They form a family of harmonics of about 52.5 Hz, each with sidebands at ±5.13 Hz: 47.36,
    52.49 and 57.62 Hz (33 dB), then about 99.85/105.2, 157.7, 210.2, 262.7 and 315.2 Hz.
  * Their frequency is the same at 1500 and 900 rpm.
  * They are neither f_e (100 / 60 Hz) nor the switching frequency. Their origin is not
    established here.
  * At 1500 rpm they fall in the 2BSF h = 1..3, BPFO h = 2 and BPFI h = 2..3 windows.
* **The 100 Hz line is also fixed in Hz.**
  * At 1500 rpm it carries three labels (4×, 1 f_e, fixed Hz).
  * At 900 rpm it stays at 99.85 Hz (27 dB), where it is neither 4× nor an f_e multiple.
  * At 900 rpm, 8× = 2 f_e = 119.87 Hz is present as well (17 dB, 67 % of records).
* **The inverter switching frequency is not in the vibration.** It is 15 987 Hz in the phase
  current, but only 0.6–0.8 dB above the local median in the vibration PSD. The largest vibration
  line in 2–31 kHz is at 4.0–4.8 kHz.

fig 11 (`fig11_comb_windows_census.png`):
* (a) comb windows vs integer orders for CWRU 6205, CWRU 6203 and Paderborn 6203;
* (b, c) mean healthy SES at 1500 and 900 rpm, windows shaded, recurring peaks marked by class.

## A3: remedies (whole 4-s records, one decision each)

Settings, fixed before scoring:

* **s_max = 0.28 %, ε = 0.56 %:** the 5th and 95th percentiles of the defect-peak offset in the 40
  CWRU drive-end Phase 1 records diagnosed correctly. That slip distribution runs from −0.31 % to
  +1.64 %, with median +0.21 %.
* **KA01, reported separately:** its BPFO peak sits at +0.31 % (P5–P95 +0.26…+0.37 %) at h = 1,
  and at +0.32 % at h = 2 and h = 3. That is above the kinematic value, not below it as slip would
  predict, and inside ε.
* **R2:** 27 lines fixed in Hz, from the calibration records only.
* **R6:** the band is 22–26 kHz (the most impulsive band of the healthy calibration data).
* **R4 gates** (Y = separable tooth, h = 1, 2, 3):
  * 1500 rpm: BPFI YnY, BPFO YnY, 2BSF nnn. The gated BPFI h = 2 and BPFO h = 2 teeth hold the
    fixed lines at 247.31 and 152.59 Hz.
  * 900 rpm: BPFI YYY, BPFO YYY, 2BSF nnn.
* **Check:** the plain path reproduces comb(daes(record)) to 2e−07.

| Variant | balanced acc. (%) | recall H / I / O (%) | ball (%) | N15_M07_F10 | N09_M07_F10 | N15_M01_F10 | N15_M07_F04 |
|---|---|---|---|---|---|---|---|
| E7 DAES rule, 1.0-s intervals (reference) | 43.1 | 99.2 / 6.5 / 23.5 | 0.0 | 45.3 | 37.9 | 43.5 | 45.5 |
| whole record, no remedy (reference) | 46.5 | 96.9 / 15.0 / 27.5 | 0.0 | 46.2 | 38.9 | 48.9 | 51.9 |
| R1 synchronous notch | 45.7 | 96.9 / 14.5 / 25.8 | 0.0 | 45.3 | 38.9 | 48.6 | 50.2 |
| R1b TSA residual | 46.4 | 97.9 / 20.5 / 20.8 | 0.0 | 46.9 | 38.6 | 49.7 | 50.4 |
| R2 fixed-Hz notch | 49.6 | 99.0 / 24.2 / 25.6 | 5.3 | 52.3 | 43.6 | 51.5 | 51.0 |
| R3 slip-aware windows | 49.5 | 97.9 / 30.2 / 20.2 | 0.0 | 50.0 | 45.6 | 51.2 | 51.1 |
| R4 gating | 46.5 | 99.0 / 24.0 / 16.7 | 0.0 | 50.9 | 38.9 | 50.5 | 45.9 |
| R5 per-condition calibration | 48.7 | 95.8 / 21.5 / 28.7 | 1.1 | 47.7 | 47.5 | 47.9 | 51.6 |
| R6 SK band | 38.5 | 100.0 / 10.0 / 5.4 | 0.0 | 39.3 | 33.3 | 40.3 | 40.9 |
| **R3 + R4 + R5 (chosen)** | **62.0** | 95.8 / 31.5 / 58.8 | 0.0 | 74.5 | 47.3 | 66.5 | 59.8 |
| R1 + R3 + R4 + R5 | 62.0 | 96.9 / 30.5 / 58.5 | 0.0 | 74.2 | 47.0 | 65.9 | 60.8 |
| R2 + R3 + R4 + R5 | 61.8 | 95.8 / 31.0 / 58.5 | 0.0 | 74.5 | 45.6 | 66.6 | 60.5 |
| R1 + R2 + R3 + R4 + R5 | 61.6 | 95.8 / 30.8 / 58.3 | 0.0 | 74.2 | 45.6 | 66.2 | 60.5 |
| R3 + R4 | 60.7 | 95.8 / 29.5 / 56.7 | 0.0 | 69.4 | 46.2 | 66.1 | 61.0 |
| best variant with R1b (corrected, E10 / 1.4) | 61.0 | 96.9 / 32.2 / 53.8 | 0.0 | 74.2 | 46.8 | 62.3 | 60.6 |

The best variant with R1b is R1b + R3 + R4 + R5. All 128 variants are in `e8_remedies.md`.

**Erratum (E10 / 1.4, fresh-eyes audit).** In the first E8 run the R3 tooth width on the R1b (angle-domain) path was computed with the record length in seconds instead of revolutions, so the 32 R1b + R3 variants used teeth 1/f_r times too wide. Corrected and re-run: those 32 rows changed (the best, R1b + R3 + R4 + R5, from 51.1 to 61.0 %); the other 96 rows are identical; the best R1b variant was R1b + R2 + R4 + R5 (51.6 %) before. The selection is unchanged (R3 + R4 + R5, 62.0 %). Details: `e10_audit.md`.

**Selection:** the rule was fixed before the run: the fewest remedies within 1 pp of the best
(62.0 %). It picks R3 + R4 + R5; the 4-remedy variant with R1 ties at 62.0 % but uses one more
remedy. Per-bearing results played no part.

Per bearing (accuracy %, evaluation records):

| Variant | K001 | K002 | K003 | KA01 | KA03 | KA05 | KA06 | KA07 | KA09 | KI01 | KI03 | KI05 | KI07 | KI08 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E7 1.0 s | 100 | 98 | 100 | 96 | 18 | 6 | 15 | 3 | 3 | 0 | 30 | 1 | 1 | 0 |
| whole record | 100 | 91 | 100 | 100 | 10 | 29 | 16 | 6 | 4 | 0 | 60 | 0 | 11 | 4 |
| R3 + R4 + R5 | 100 | 88 | 100 | 100 | 45 | 16 | 75 | 42 | 74 | 100 | 0 | 12 | 18 | 28 |

## A4: E5 (CWRU fan end) with the chosen set

| Decision length | Rule | bal. acc. 4-class (%) | bal. acc. N / IR / OR (%) | recall N / IR / OR / B (%) | eval segments |
|---|---|---|---|---|---|
| 2048 samples | E5 physics_rule (reference) | 46.9 | 62.2 | 99.5 / 47.5 / 39.5 / 0.9 | 660 / 1980 / 3300 / 1980 |
| 2048 samples | plain DAES comb rule | 59.4 | 73.5 | 99.1 / 62.8 / 58.7 / 16.8 | same |
| 2048 samples | R3 + R4 + R5 (every channel gated) | 25.0 | 33.3 | 100 / 0 / 0 / 0 | same |
| 1-s segments | plain DAES comb rule | 75.2 | 86.2 | 100.0 / 93.3 / 65.3 / 42.2 | 12 / 90 / 150 / 90 |
| 1-s segments | R3 + R4 + R5 | 57.9 | 77.2 | 83.3 / 82.2 / 66.0 / 0.0 | same |
| 4-s segments | plain DAES comb rule | 56.9 | 55.6 | 33.3 / 100.0 / 33.3 / 61.1 | 3 / 18 / 30 / 18 |
| 4-s segments | R3 + R4 + R5 | 49.7 | 66.3 | 33.3 / 88.9 / 76.7 / 0.0 | same |

* **The chosen set does not carry over to CWRU fan end.**
  * At 0.17 s, R4 correctly declares nothing separable, so the rule calls every segment healthy.
  * At 1 s, ball is gated (25 % of the 4-class metric is lost), and the plain DAES rule is better
    even on N / IR / OR (86.2 vs 77.2 %).
* **The 4-s rows rest on 3 healthy evaluation and 9 calibration segments.** They are too few to
  read.

## The hypothesis: what was confirmed, what was refuted

* **Confirmed: interferers inside the comb windows raise the healthy baseline.**
  * Every comb window of the 6203 holds an integer shaft order (A1).
  * At 1500 rpm, 23 recurring healthy lines sit inside the windows, with class means of 14.9–24.2 dB (A2).
  * Narrowing the windows to the slip-aware tooth intervals (R3) and dropping the teeth that hold
    an interferer (R4) raises balanced accuracy from 46.5 to 60.7 %. Adding per-condition
    calibration (R5) brings it to 62.0 %. Outer-race recall rises from 27.5 to 58.8 %.
* **Confirmed: 2BSF is not diagnosable by envelope analysis on this machine.** 2BSF lies 0.17 %
  from 4× = f_e and from a fixed 100 Hz line. No record length used here separates it.
* **Refuted: the interferers are mainly shaft-synchronous.**
  * Most in-window lines are fixed in Hz (15 of 23 at 1500 rpm).
  * Removing synchronous content does not help: R1 gives 45.7 % and R1b (TSA) 46.4 %, against
    46.5 % with no remedy.
  * Notching the fixed lines (R2) helps alone (49.6 %), but adds nothing on top of R3 + R4 + R5.
* **Refuted: inverter switching is involved.** It is not visible in the vibration. Choosing the
  band by spectral kurtosis on healthy data (R6) hurts: it picks the most impulsive healthy band,
  22–26 kHz, and gives 38.5 %.
* **Not supported: slip of 1–2 %.** KA01's BPFO peak sits 0.31 % *above* the kinematic value,
  like CWRU drive end (median +0.21 %). The narrow ε window is what made R3 work.
* **Still weak:**
  * inner race (31.5 % recall), and the 900 rpm condition (47.3 %);
  * KI03 drops from 60 % (whole record) to 0 %.
  * The remedies are machine- and record-length-specific: A4 shows they do not transfer to CWRU
    fan end at E5's window length.

## Proposed frozen configuration for the single test run

To be confirmed by the project owner before `PDM_UNLOCK_TEST=1` is set (once, on explicit
instruction).

1. **Input:** every test measurement as one whole record (about 4 s, native 64 kHz,
   `vibration_1`), with the record's mean measured speed.
2. **Spectrum:** the DAES pre-processing exactly as in `pdm.dsp.remedies.spectrum` with no band,
   i.e. the same as `pdm.dsp.daes.daes`:
   * CPW, squared envelope, Hann;
   * FFT zero-padded to 2^ceil(log2(8N));
   * L = log(S / median over 0.5–25 orders).
3. **Evidence (R3):** per channel BPFI / BPFO and harmonic h = 1..3, the largest L (clipped to
   −3…8) inside [h o_d (1 − 0.0028) − Δ, h o_d (1 + 0.0056) + Δ], with Δ = 1/(T f_r).
4. **Gating (R4):**
   * Use `pdm.diagnosability.assess` with T = 4 s and the condition's mean speed.
   * Interferers: integer orders 1–30, f_e = 4 f_r multiples, and the 27 fixed-Hz lines in
     `e8_remedies.jsonl` (dev calibration census).
   * Expected gates: 2BSF off; BPFI h = 2 and BPFO h = 2 off at 1500 rpm; everything else on.
   * The ball class is never predicted. It is reported as "not diagnosable by envelope analysis on
     this machine".
5. **Calibration (R5):** per operating condition, on the healthy measurements 1–12 of the test
   split's healthy bearings (K004–K006: 36 records per condition), as the dev protocol does for
   K001–K003.
   * Each channel is standardised with the healthy mean and SD.
   * The threshold is the 99th percentile of the max z (np.percentile, linear interpolation; with
     n = 36 it lies 65 % of the way from the second-largest to the largest value).
   * Decision: above the threshold, the class of the largest z (inner or outer race); otherwise
     healthy.
6. **Scoring:** as E7 and E8: 3-class balanced accuracy on the remaining measurements; recall per
   class, per condition and per bearing.
7. **Code:** `scripts/e8_remedies.py`, variant `("raw", "full", "none", "R3", "R4", "R5")`.

**Expected:** dev balanced accuracy 62.0 %. It is optimistic, because the variant was selected
from 128 variants on the same dev records.
