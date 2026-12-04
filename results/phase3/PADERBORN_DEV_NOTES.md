# Phase 3b notes: Paderborn development split (fig 9, E7)

Development split only. The test split was never loaded (`PDM_UNLOCK_TEST` was not set). No
setting was chosen or changed because of the numbers below. They are reported for review first.

## Data

28 archives of the Zenodo mirror (doi:10.5281/zenodo.15845309, CC BY 4.0), all MD5-verified
(`paderborn_md5.log`). 2240 measurements converted (80 per bearing), no unreadable files.
Channels read from the files: `vibration_1` (raster HostService, 64 kHz, 256 823 samples, about
4.01 s), `speed` (Mech_4kHz), force, torque, phase currents, temperatures. The sampling rate comes
from the raster name, not from the record length.

## fig 9: is the defect comb there? Only partly

Comb evidence of the mean DAES (`fig9_daes_dev.json`; channels BPFI / BPFO / 2BSF):

| Bearing | 1500 rpm (N15_M07_F10) | 900 rpm (N09_M07_F10) |
|---|---|---|
| K001 healthy | 1.22 / 1.18 / **2.39** | 1.03 / 1.06 / 1.09 |
| KA01 outer race | 1.56 / **2.41** / 2.33 | 1.24 / **1.96** / 1.01 |
| KI01 inner race | 1.73 / 1.91 / **2.16** | **1.34** / 1.15 / 0.98 |

* **Outer race (KA01):** BPFO is the strongest channel at both speeds, but the comb at u = 1, 2, 3
  is not clean. Every channel carries many peaks off the harmonics.
* **Inner race (KI01):** the expected BPFI comb is **not there** at 1500 rpm (2BSF is strongest)
  and only weakly at 900 rpm.
* **Healthy (K001)** has strong peaks in every channel. At 1500 rpm its 2BSF channel is the
  strongest of all six panels.
* **A confound, by arithmetic:** for this bearing 2BSF = 3.9932 shaft orders, almost exactly 4.
  At 1500 rpm, 4 x shaft speed and 2BSF are 0.17 Hz apart, while a 1-s window resolves 1 Hz. So
  any content at 4, 8, 12 x shaft speed falls exactly on the 2BSF comb (u = 1.002, 2.003, 3.005).
  Whether the healthy rig has such content was not tested separately.

## E7 (`e7_dev_summary.md`, fig 10)

Chance level for 3-class balanced accuracy is 33.3 %.

* **DAES comb rule:** 34.1 / 40.2 / 45.0 / 43.1 % at 0.17 / 0.34 / 0.68 / 1.0 s. Healthy recall is
  99 % at every interval (calibrated on healthy data); inner 1-12 %, outer 2-24 %.
  * It detects KA01 (95.6 % at 1.0 s) and partly KI03 (30.4 %) and KA03 (18.5 %); the other
    artificial bearings are mostly called healthy.
  * It never predicts "ball", even though the 2BSF confound above is visible in the mean DAES.
    After z-scoring on healthy calibration data, a constant 2BSF peak is part of the baseline.
* **WDCNN, every variant:** at or below chance (16.5-29.7 %).
  * Plain WDCNN calls almost no healthy interval healthy (0.0 %), and 13-20 % of its decisions are
    "ball".
  * The scale factor (0.3557: CWRU healthy RMS 0.0603 / Paderborn calibration RMS 0.1696) moves
    most decisions to "outer race" (outer recall 66-71 %, inner 7-10 %, healthy 7-12 %).
  * AdaBN on all dev windows (uses unlabelled target data, including faulty) is the worst
    (16.5-19.3 %).
  * Commissioning AdaBN (healthy calibration windows only) does not help either (23.8-24.6 %).
* **Hybrids:** at most 34.4 % (hybrid with the scaled WDCNN at 0.34 s). The DAES override adds
  little because the rule rarely fires on faulty bearings.
* **Longer intervals** help the DAES rule (34 → 45 %) but not WDCNN, as on CWRU (E6).

## Possible reasons (not tested; listed for the review, nothing was changed)

* The DAES pipeline whitens and envelopes the whole 0-32 kHz band. On CWRU (12 kHz) that worked.
  The Paderborn signal may be dominated by components that are not bearing impacts: inverter
  switching and electrical interference, or other machine harmonics. A band-selection step (as in
  Phase 1, spectral kurtosis) is not part of the DAES.
* The artificial damages differ in size and kind (EDM, drilling, engraving), and some are very
  small. Their individual signatures were not checked beyond fig 9 (KA01, KI01).
* WDCNN was trained on one rig (CWRU, 12 kHz, different sensor, mounting and machine). Its input
  distribution on Paderborn is far outside the training data. AdaBN's re-normalisation does not
  bridge that.
