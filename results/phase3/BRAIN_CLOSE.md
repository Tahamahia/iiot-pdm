# Brain close (Phases 1–3): what is verified, what is frozen, what the test will be compared to

Dev split only. The Paderborn test split is still locked; `PDM_UNLOCK_TEST` was never set. Every number below is from
the results file named next to it.

## Verified, and how

| Check | How | Result | File |
|---|---|---|---|
| Data integrity | sha256 of every dev and test .mat (test bytes only, not parsed); per-record length, NaN/Inf, clipping, speed, torque, force | 0 dev/test coincidences, 0 duplicates, 0 mislabelled records; 3 RMS outliers (KI07, KI08), kept | `e10_data_audit.md` |
| K002 | P2 predictions, features vs K001/K003, census lines, side channels, documentation | not a data defect: K002's run really differs (RMS 0.51–0.62×, speed SD 2.4–5.5×, +3 to +5 °C, 135 extra envelope lines) | `e10_k002.md` |
| Independent implementation | `matlab/verify_p1.m` written from the specification, on the original .mat files | 100 % decision agreement on 112 check and 144 calibration records, for E8 and for the frozen config; max-z difference ≤ 0.004 against a smallest margin of 0.032 | `e10_matlab.md`, `e10_final_matlab.md` |
| Fresh-eyes code audit | subagent given only the specification and the code | 10 findings: 1 real bug (Δ units on the R1b path) fixed and E8 re-run, selection unchanged; asserts added; the rest documented | `e10_audit.md` |
| Reproducibility | every experiment re-run with its committed script | identical: E4 seed 0, E7, E8 (census, remedies, E5 re-check), E9 (all folds, seeds). E6 not bit-identical: comb-rule decisions are identical, but thresholds differ by up to 0.0075 and the JAX harmonic detector by up to 2.9 pp per run; no conclusion changes | `e10_reproduce.md`, `../MANIFEST.md` |
| Selection optimism | nested selection over the 128 E8 variants | leave one bearing out 62.0 % (R3 + R4 + R5 chosen 14/14); P2 3-fold 61.2 % | `e10_close.md` |
| Frozen pipeline | `final_test.py --dry-run-dev`: hash and clean-tree checks; model recomputed from dev equals the config; dev reference reproduced exactly; LogReg refit difference 0 | all pass | `final_test_dryrun.md` |

## Candidates (Amendment 2, rule fixed before any number): adopted / rejected

The adoption rule requires a balanced-accuracy gain of more than 1 pp, or a healthy-recall gain of at least 5 pp at a balanced-accuracy cost of at most 1 pp. Scores are under LOHBO.

| Candidate | LOHBO balanced acc. | Δ healthy recall | Decision |
|---|---|---|---|
| incumbent R3 + R4 + R5 | 62.0 % | — | **kept** |
| C1 cross-bearing threshold | 55.7 % | +7.1 pp | rejected (−6.3 pp) |
| C2 contact angle 8.48° | 56.1 % | +8.3 pp | rejected (−5.9 pp) |
| C5 documented D = 29.05 mm | 50.2 % | +3.3 pp | rejected (−11.8 pp) |
| C1 + C2 | 54.5 % | +15.8 pp | rejected (−7.6 pp) |
| C1 + C5 | 47.6 % | +15.4 pp | rejected (−14.4 pp) |
| C4 P2 ensemble (CV mean) | 66.7 % vs LogReg 67.5 % | — | rejected |

Every candidate buys healthy recall with a larger loss of fault recall. (Source: `e10_candidates.md`.)

## Frozen configuration (`configs/final_test_v1.json`, code commit 84e370a)

**P1: incumbent R3 + R4 + R5**
* Geometry and windows:
  * 6203, D = 28.55 mm, contact angle 0;
  * s_max = 0.00279, ε = 0.00563;
  * tooth windows per condition as listed in the config.
* Gating and calibration:
  * the 27 fixed lines;
  * gate speeds from K001–K003 measurements 1–12;
  * gates BPFI / BPFO: YnY at 1500 rpm and YYY at 900 rpm; 2BSF always gated;
  * thresholds 2.259 (N15_M07_F10), 2.233 (N09), 2.221 (M01), 2.481 (F04).
* The secondary recomputes only the mean / SD / threshold, on K004–K006 measurements 1–12.

**P2**
* LogReg_DAES.
* WDCNN seeds 0–2: 12 kHz input, 2048-sample windows, majority vote per record.
* No ensemble.

**Integrity**
* sha256 of 14 sources and 4 models.
* `final_test.py` refuses to run on any mismatch, on a dirty tree, or without `PDM_UNLOCK_TEST=1`.

## Dev reference (what the test numbers will be read against)

| Result | balanced accuracy | 95 % bearing bootstrap | file |
|---|---|---|---|
| **P1 primary analogue (LOHBO)** | **62.0 %** (healthy 82.5, inner 40.2, outer 63.4) | [49.1, 75.6] | `e10_p1_dev.md` |
| P1 C3, groups of 5 | 62.7 % | [48.4, 77.0] | `e10_p1_dev.md` |
| P1 secondary analogue (E8 protocol) | 62.0 % (healthy 95.8) | [50.3, 75.7] | `e10_p1_dev.md` |
| P2 LogReg_DAES, 3-fold CV | 67.5 ± 11.9 % | [45.8, 85.1] | `e9_p2_dev_cv.md`, `e10_close.md` |
| P2 WDCNN, 3-fold CV | 61.4 ± 2.9 % (pooled 63.6) | [40.3, 83.6] | `e9_p2_dev_cv.md`, `e10_close.md` |

With 3 healthy, 5 inner and 6 outer dev bearings, each interval reaches about 13 to 23 pp either side of the point value.

## Known limitations

* **Healthy run-to-run variability (K002).** Held out, K002 scores 55.0 % with P1 and 0 % with P2. Three healthy dev bearings cannot represent the variation between runs, and the test has three new ones (K004–K006).
* **Inner race.** LOHBO inner recall is 40.2 %. KI03 scores 8.8 % and KI05 25.8 %.
* **900 rpm.** LOHBO balanced accuracy is 45.9 % at N09_M07_F10, against 61.9–73.3 % at 1500 rpm.
* **Ball faults are not diagnosable on the 6203.** 2BSF lies on 4× = f_e at D = 28.55 mm and is gated at every condition. A ball prediction is counted wrong.
* **Pitch diameter.** The documentation gives 29.05 mm for the IBU / MTK bearings; the frozen configuration uses 28.55 mm for every bearing (C5 was rejected on dev). The physics note (`e10_geometry.md`, dev only) finds clear defect peaks on three dev bearings, all MTK (KA01, KI01, KI03); no IBU faulty bearing passes its clear-peak criterion. KA01's BPFO sits at +0.32 % against 28.55 mm. Two explanations fit that, and they predict different BPFI offsets: A, 28.55 mm with an ≈ 8.2° contact angle (BPFI −0.19 %); B, 29.05 mm with ≈ 0.22 % slip (BPFI −0.55 %). The pre-set inner-race test returns "supports B", but it rests on two bearings that disagree: KI01 (7 teeth) sits at −0.21 %, matching A, and KI03 (a single h3 tooth) at −0.92 %. The geometry question is therefore not settled on dev. The FAG test bearings are documented at 28.55 mm; S1 of Amendment 3 reports them separately.
* **Gating margin.** 6 of the 18 frozen separable teeth have an interferer within 2 bins (the Hann main lobe) of the tooth window (`e10_geometry.md` §3):
  * BPFI h1 at every condition (5x: 0.59 bins at 900 rpm, 1.64 at 1500 rpm);
  * BPFI h2 at 900 rpm (the 147.22 Hz line, 1.77 bins);
  * BPFO h1 at 900 rpm (3x, 1.74 bins).
  This is limitation (b) of Amendment 3; the frozen gates are unchanged.
* **Test-split facts from the documentation only.** KI04 and KI14 also carry an outer-race damage. KA04, KA15, KI16 and KI21 are FAG bearings.
* **E6 is not bit-reproducible** (see above). R1b is unreliable on the 60 records whose vibration outlasts the speed channel. R1b is not part of the frozen pipeline.
