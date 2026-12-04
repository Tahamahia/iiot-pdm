# E7 - CWRU-trained models on the Paderborn development split (dev only; test split locked)

Trained on CWRU drive end only (E5 training set). Paderborn dev: healthy K001-K003; artificial outer race KA01, KA03, KA05, KA06, KA07, KA09; artificial inner race KI01, KI03, KI05, KI07, KI08; four operating conditions. Calibration (no fault labels): healthy measurements 1-12 per bearing and condition. Evaluation: healthy measurements 13-20 and all measurements of the artificial bearings. Evaluation intervals per class (healthy / inner / outer) at 0.17 s: [2210, 9224, 11080].

Metric: 3-class balanced accuracy (healthy / inner / outer); a "ball" prediction counts as wrong. WDCNN and hybrids: mean ± SD over seeds 0 1 2 (PyTorch); the DAES rule has no seed.
Scale factor (RMS of CWRU healthy training windows / RMS of Paderborn calibration windows): **0.3557** (0.06032 / 0.1696).
DAES rule thresholds (99th percentile of the calibration max-z, pooled over conditions): 0.17 s: 2.98, 0.34 s: 2.77, 0.68 s: 2.62, 1.00 s: 2.59.

Variants: `WDCNN` = plain; `WDCNN_scaled` = scaled; `WDCNN+AdaBN_all_dev` = AdaBN on all unlabelled dev windows (uses unlabelled target data, including faulty); `WDCNN+AdaBN_commissioning` = AdaBN on the calibration windows only (healthy target data, no labels). Hybrid = the DAES rule's inner/outer decision overrides WDCNN, otherwise the WDCNN vote.
No setting was chosen or changed because of these numbers.

## Overall

| Interval | Model | Balanced 3 cl. | Healthy | Inner | Outer | Predicted ball |
|---|---|---|---|---|---|---|
| 0.17 s | DAES_comb | 34.1 % | 99.1 % | 1.2 % | 2.1 % | 0.0 % |
| 0.17 s | WDCNN | 23.6 ± 3.5 % | 0.0 ± 0.0 % | 24.7 ± 8.5 % | 46.0 ± 4.9 % | 19.5 ± 9.3 % |
| 0.17 s | WDCNN_scaled | 28.6 ± 1.3 % | 7.9 ± 9.2 % | 7.2 ± 2.4 % | 70.8 ± 4.4 % | 5.1 ± 3.9 % |
| 0.17 s | WDCNN+AdaBN_all_dev | 17.9 ± 2.2 % | 0.3 ± 0.2 % | 21.2 ± 3.2 % | 32.3 ± 3.7 % | 29.0 ± 1.6 % |
| 0.17 s | WDCNN+AdaBN_commissioning | 24.1 ± 5.0 % | 3.9 ± 0.9 % | 16.8 ± 5.8 % | 51.6 ± 10.8 % | 21.3 ± 4.0 % |
| 0.17 s | hybrid(WDCNN) | 23.8 ± 3.7 % | 0.0 ± 0.0 % | 25.6 ± 8.4 % | 45.6 ± 5.3 % | 19.3 ± 9.2 % |
| 0.17 s | hybrid(WDCNN_scaled) | 29.3 ± 1.2 % | 7.8 ± 9.1 % | 8.4 ± 2.4 % | 71.6 ± 4.3 % | 5.1 ± 3.9 % |
| 0.17 s | hybrid(WDCNN+AdaBN_all_dev) | 18.0 ± 2.2 % | 0.3 ± 0.2 % | 22.0 ± 3.1 % | 31.6 ± 3.7 % | 28.8 ± 1.6 % |
| 0.17 s | hybrid(WDCNN+AdaBN_commissioning) | 24.0 ± 5.0 % | 3.9 ± 0.9 % | 17.7 ± 5.6 % | 50.6 ± 10.6 % | 21.2 ± 4.0 % |
| 0.34 s | DAES_comb | 40.2 % | 99.4 % | 10.1 % | 11.2 % | 0.0 % |
| 0.34 s | WDCNN | 23.5 ± 3.4 % | 0.1 ± 0.1 % | 32.3 ± 10.0 % | 38.1 ± 2.9 % | 13.0 ± 7.7 % |
| 0.34 s | WDCNN_scaled | 29.7 ± 2.0 % | 12.0 ± 13.7 % | 10.4 ± 2.6 % | 66.6 ± 5.8 % | 2.7 ± 2.3 % |
| 0.34 s | WDCNN+AdaBN_all_dev | 19.3 ± 1.9 % | 0.6 ± 0.4 % | 25.4 ± 3.7 % | 31.9 ± 2.2 % | 20.3 ± 2.1 % |
| 0.34 s | WDCNN+AdaBN_commissioning | 24.6 ± 4.7 % | 7.3 ± 1.7 % | 19.0 ± 6.5 % | 47.3 ± 9.2 % | 13.8 ± 4.1 % |
| 0.34 s | hybrid(WDCNN) | 26.9 ± 4.1 % | 0.1 ± 0.1 % | 39.3 ± 9.2 % | 41.2 ± 4.7 % | 12.1 ± 7.2 % |
| 0.34 s | hybrid(WDCNN_scaled) | 34.4 ± 2.1 % | 12.0 ± 13.7 % | 19.5 ± 2.4 % | 71.6 ± 5.6 % | 2.3 ± 2.3 % |
| 0.34 s | hybrid(WDCNN+AdaBN_all_dev) | 21.3 ± 1.1 % | 0.6 ± 0.4 % | 30.9 ± 2.0 % | 32.2 ± 1.9 % | 19.6 ± 1.9 % |
| 0.34 s | hybrid(WDCNN+AdaBN_commissioning) | 25.9 ± 3.6 % | 7.3 ± 1.7 % | 25.6 ± 3.9 % | 44.7 ± 7.7 % | 13.5 ± 4.0 % |
| 0.68 s | DAES_comb | 45.0 % | 98.8 % | 12.3 % | 23.9 % | 0.0 % |
| 0.68 s | WDCNN | 22.6 ± 4.1 % | 0.0 ± 0.0 % | 26.8 ± 10.4 % | 40.9 ± 4.6 % | 16.3 ± 9.1 % |
| 0.68 s | WDCNN_scaled | 28.7 ± 0.8 % | 8.8 ± 9.9 % | 9.4 ± 4.0 % | 68.0 ± 5.3 % | 3.6 ± 3.4 % |
| 0.68 s | WDCNN+AdaBN_all_dev | 17.3 ± 1.9 % | 0.1 ± 0.1 % | 20.5 ± 3.6 % | 31.2 ± 2.6 % | 24.9 ± 1.9 % |
| 0.68 s | WDCNN+AdaBN_commissioning | 23.9 ± 5.9 % | 3.3 ± 1.3 % | 16.2 ± 7.8 % | 52.2 ± 12.3 % | 19.2 ± 4.3 % |
| 0.68 s | hybrid(WDCNN) | 27.2 ± 4.0 % | 0.0 ± 0.0 % | 29.8 ± 7.5 % | 51.9 ± 5.9 % | 14.1 ± 7.7 % |
| 0.68 s | hybrid(WDCNN_scaled) | 33.3 ± 1.5 % | 8.7 ± 9.8 % | 15.0 ± 1.0 % | 76.2 ± 4.6 % | 1.9 ± 2.3 % |
| 0.68 s | hybrid(WDCNN+AdaBN_all_dev) | 22.2 ± 0.8 % | 0.1 ± 0.1 % | 24.6 ± 2.1 % | 41.9 ± 1.7 % | 22.2 ± 1.1 % |
| 0.68 s | hybrid(WDCNN+AdaBN_commissioning) | 26.8 ± 3.1 % | 3.3 ± 1.3 % | 22.3 ± 3.3 % | 54.8 ± 7.6 % | 17.7 ± 3.9 % |
| 1.00 s | DAES_comb | 43.1 % | 99.2 % | 6.5 % | 23.5 % | 0.0 % |
| 1.00 s | WDCNN | 22.7 ± 4.5 % | 0.0 ± 0.0 % | 23.3 ± 9.5 % | 44.7 ± 7.0 % | 18.1 ± 9.8 % |
| 1.00 s | WDCNN_scaled | 28.8 ± 1.0 % | 7.0 ± 8.1 % | 9.2 ± 4.2 % | 70.2 ± 4.5 % | 4.0 ± 3.8 % |
| 1.00 s | WDCNN+AdaBN_all_dev | 16.5 ± 1.8 % | 0.0 ± 0.0 % | 18.7 ± 2.4 % | 30.8 ± 3.2 % | 27.5 ± 2.0 % |
| 1.00 s | WDCNN+AdaBN_commissioning | 23.8 ± 5.7 % | 2.1 ± 1.1 % | 15.8 ± 6.9 % | 53.4 ± 12.4 % | 20.5 ± 3.5 % |
| 1.00 s | hybrid(WDCNN) | 25.9 ± 4.4 % | 0.0 ± 0.0 % | 22.9 ± 6.7 % | 54.9 ± 8.3 % | 16.3 ± 8.7 % |
| 1.00 s | hybrid(WDCNN_scaled) | 32.5 ± 1.1 % | 6.9 ± 7.9 % | 8.7 ± 1.1 % | 81.8 ± 3.9 % | 2.4 ± 2.6 % |
| 1.00 s | hybrid(WDCNN+AdaBN_all_dev) | 20.2 ± 0.9 % | 0.0 ± 0.0 % | 19.3 ± 1.4 % | 41.2 ± 2.3 % | 25.3 ± 1.3 % |
| 1.00 s | hybrid(WDCNN+AdaBN_commissioning) | 25.9 ± 3.4 % | 2.1 ± 1.1 % | 17.8 ± 3.6 % | 57.8 ± 8.1 % | 19.4 ± 3.2 % |

## Balanced 3-class accuracy per operating condition (%)

| Interval | Model | N09_M07_F10 | N15_M01_F10 | N15_M07_F04 | N15_M07_F10 |
|---|---|---|---|---|---|
| 0.17 s | DAES_comb | 33.0 | 34.4 | 34.6 | 34.4 |
| 0.17 s | WDCNN | 28.8 ± 2.0 | 21.7 ± 5.2 | 21.8 ± 4.6 | 22.0 ± 4.7 |
| 0.17 s | WDCNN_scaled | 30.6 ± 3.4 | 27.8 ± 1.4 | 27.6 ± 2.6 | 28.7 ± 1.2 |
| 0.17 s | WDCNN+AdaBN_all_dev | 22.9 ± 1.8 | 15.4 ± 2.5 | 17.8 ± 3.4 | 15.7 ± 2.7 |
| 0.17 s | WDCNN+AdaBN_commissioning | 24.7 ± 2.1 | 23.7 ± 5.9 | 21.0 ± 6.8 | 27.0 ± 6.0 |
| 0.17 s | hybrid(WDCNN) | 28.5 ± 1.9 | 21.9 ± 5.3 | 22.4 ± 4.8 | 22.2 ± 4.9 |
| 0.17 s | hybrid(WDCNN_scaled) | 30.2 ± 3.3 | 28.7 ± 1.4 | 28.5 ± 2.5 | 29.7 ± 1.2 |
| 0.17 s | hybrid(WDCNN+AdaBN_all_dev) | 22.7 ± 1.7 | 15.4 ± 2.4 | 18.0 ± 3.3 | 15.7 ± 2.7 |
| 0.17 s | hybrid(WDCNN+AdaBN_commissioning) | 24.5 ± 2.1 | 23.6 ± 5.8 | 21.1 ± 6.7 | 26.9 ± 5.9 |
| 0.34 s | DAES_comb | 34.5 | 41.8 | 42.6 | 42.0 |
| 0.34 s | WDCNN | 28.9 ± 0.7 | 21.1 ± 5.8 | 22.9 ± 3.8 | 21.1 ± 5.2 |
| 0.34 s | WDCNN_scaled | 31.7 ± 4.8 | 28.7 ± 0.7 | 29.0 ± 3.9 | 29.2 ± 0.8 |
| 0.34 s | WDCNN+AdaBN_all_dev | 26.1 ± 0.6 | 15.2 ± 2.7 | 20.7 ± 3.0 | 15.1 ± 2.4 |
| 0.34 s | WDCNN+AdaBN_commissioning | 27.3 ± 1.3 | 21.9 ± 5.3 | 24.5 ± 6.9 | 24.5 ± 5.7 |
| 0.34 s | hybrid(WDCNN) | 30.0 ± 0.7 | 24.1 ± 6.7 | 29.0 ± 3.6 | 24.3 ± 6.3 |
| 0.34 s | hybrid(WDCNN_scaled) | 31.9 ± 4.8 | 34.2 ± 0.4 | 36.6 ± 3.7 | 34.8 ± 0.5 |
| 0.34 s | hybrid(WDCNN+AdaBN_all_dev) | 27.3 ± 0.6 | 17.2 ± 1.9 | 23.6 ± 1.3 | 16.9 ± 1.7 |
| 0.34 s | hybrid(WDCNN+AdaBN_commissioning) | 28.1 ± 0.9 | 23.4 ± 3.9 | 26.4 ± 5.3 | 25.6 ± 4.3 |
| 0.68 s | DAES_comb | 37.9 | 45.8 | 48.7 | 47.5 |
| 0.68 s | WDCNN | 28.6 ± 0.9 | 20.2 ± 7.1 | 21.6 ± 3.9 | 19.9 ± 6.1 |
| 0.68 s | WDCNN_scaled | 31.1 ± 3.8 | 27.7 ± 2.4 | 27.6 ± 2.7 | 28.6 ± 2.4 |
| 0.68 s | WDCNN+AdaBN_all_dev | 24.7 ± 0.5 | 13.4 ± 2.8 | 17.6 ± 3.2 | 13.3 ± 2.9 |
| 0.68 s | WDCNN+AdaBN_commissioning | 26.0 ± 1.0 | 23.0 ± 7.3 | 20.4 ± 7.3 | 26.2 ± 7.9 |
| 0.68 s | hybrid(WDCNN) | 32.6 ± 1.3 | 23.0 ± 6.2 | 28.8 ± 4.1 | 24.4 ± 5.5 |
| 0.68 s | hybrid(WDCNN_scaled) | 31.1 ± 3.8 | 31.3 ± 0.5 | 37.1 ± 2.8 | 33.8 ± 0.2 |
| 0.68 s | hybrid(WDCNN+AdaBN_all_dev) | 28.9 ± 1.0 | 17.1 ± 1.4 | 24.7 ± 0.9 | 18.1 ± 1.9 |
| 0.68 s | hybrid(WDCNN+AdaBN_commissioning) | 28.5 ± 1.0 | 24.3 ± 4.4 | 26.5 ± 4.7 | 27.7 ± 4.4 |
| 1.00 s | DAES_comb | 37.9 | 43.5 | 45.5 | 45.3 |
| 1.00 s | WDCNN | 29.1 ± 1.1 | 19.4 ± 7.3 | 22.1 ± 4.8 | 20.0 ± 6.3 |
| 1.00 s | WDCNN_scaled | 30.3 ± 2.7 | 27.8 ± 2.8 | 27.9 ± 3.0 | 29.0 ± 2.5 |
| 1.00 s | WDCNN+AdaBN_all_dev | 23.0 ± 1.0 | 13.3 ± 1.9 | 16.2 ± 3.0 | 13.5 ± 2.0 |
| 1.00 s | WDCNN+AdaBN_commissioning | 25.7 ± 1.5 | 22.9 ± 6.8 | 19.3 ± 6.7 | 27.1 ± 8.1 |
| 1.00 s | hybrid(WDCNN) | 32.9 ± 1.3 | 20.9 ± 6.2 | 27.1 ± 6.1 | 22.9 ± 5.0 |
| 1.00 s | hybrid(WDCNN_scaled) | 30.3 ± 2.7 | 30.6 ± 0.3 | 36.1 ± 2.3 | 32.8 ± 0.3 |
| 1.00 s | hybrid(WDCNN+AdaBN_all_dev) | 27.0 ± 0.5 | 15.4 ± 1.5 | 21.2 ± 1.2 | 17.0 ± 1.6 |
| 1.00 s | hybrid(WDCNN+AdaBN_commissioning) | 28.1 ± 0.4 | 23.8 ± 4.5 | 23.2 ± 4.4 | 28.3 ± 5.2 |

## Accuracy per bearing at 0.17 s (%; healthy bearings: measurements 13-20 only)

| Model | K001 | K002 | K003 | KI01 | KI03 | KI05 | KI07 | KI08 | KA01 | KA03 | KA05 | KA06 | KA07 | KA09 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DAES_comb | 99.5 | 99.1 | 98.9 | 0.2 | 4.8 | 0.3 | 0.3 | 0.4 | 12.4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| WDCNN | 0.0 | 0.0 | 0.0 | 48.0 | 25.5 | 13.8 | 11.6 | 24.6 | 64.5 | 0.0 | 38.4 | 60.5 | 65.0 | 47.6 |
| WDCNN_scaled | 2.9 | 12.6 | 8.2 | 36.1 | 0.0 | 0.0 | 0.0 | 0.0 | 31.7 | 17.3 | 99.5 | 96.6 | 91.0 | 89.1 |
| WDCNN+AdaBN_all_dev | 0.1 | 0.7 | 0.2 | 13.3 | 49.1 | 14.7 | 4.9 | 23.9 | 79.0 | 0.1 | 30.8 | 31.2 | 27.2 | 26.0 |
| WDCNN+AdaBN_commissioning | 1.4 | 7.2 | 3.1 | 0.2 | 40.7 | 20.2 | 6.0 | 16.9 | 87.0 | 26.1 | 73.2 | 37.9 | 46.1 | 39.1 |
| hybrid(WDCNN) | 0.0 | 0.0 | 0.0 | 47.8 | 29.3 | 14.1 | 11.9 | 25.0 | 67.8 | 0.0 | 36.2 | 58.5 | 64.1 | 47.2 |
| hybrid(WDCNN_scaled) | 2.9 | 12.3 | 8.1 | 36.2 | 4.8 | 0.3 | 0.3 | 0.5 | 43.1 | 16.6 | 96.9 | 94.6 | 90.2 | 88.5 |
| hybrid(WDCNN+AdaBN_all_dev) | 0.1 | 0.7 | 0.2 | 13.3 | 52.0 | 15.0 | 5.2 | 24.2 | 79.0 | 0.1 | 28.8 | 29.3 | 26.7 | 25.8 |
| hybrid(WDCNN+AdaBN_commissioning) | 1.3 | 7.2 | 3.1 | 0.4 | 44.0 | 20.6 | 6.2 | 17.2 | 87.0 | 24.9 | 70.9 | 36.2 | 45.6 | 38.9 |

## Accuracy per bearing at 1.00 s (%; healthy bearings: measurements 13-20 only)

| Model | K001 | K002 | K003 | KI01 | KI03 | KI05 | KI07 | KI08 | KA01 | KA03 | KA05 | KA06 | KA07 | KA09 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DAES_comb | 100.0 | 97.6 | 100.0 | 0.0 | 30.4 | 0.9 | 0.9 | 0.3 | 95.6 | 18.5 | 6.3 | 15.0 | 2.5 | 3.2 |
| WDCNN | 0.0 | 0.0 | 0.0 | 49.5 | 25.3 | 7.7 | 10.7 | 23.2 | 66.2 | 0.0 | 32.5 | 62.2 | 66.6 | 40.8 |
| WDCNN_scaled | 1.8 | 12.6 | 6.5 | 45.6 | 0.0 | 0.0 | 0.0 | 0.0 | 28.9 | 12.6 | 100.0 | 98.5 | 92.0 | 89.0 |
| WDCNN+AdaBN_all_dev | 0.0 | 0.0 | 0.0 | 7.3 | 52.5 | 9.7 | 0.6 | 23.8 | 78.4 | 0.0 | 29.8 | 26.1 | 25.5 | 25.2 |
| WDCNN+AdaBN_commissioning | 0.3 | 5.0 | 1.0 | 0.0 | 41.7 | 17.2 | 2.7 | 17.7 | 87.3 | 24.2 | 80.8 | 35.6 | 53.2 | 39.6 |
| hybrid(WDCNN) | 0.0 | 0.0 | 0.0 | 30.3 | 42.1 | 8.3 | 11.3 | 22.6 | 96.4 | 18.5 | 38.2 | 65.8 | 67.3 | 43.4 |
| hybrid(WDCNN_scaled) | 1.8 | 12.3 | 6.5 | 11.0 | 30.4 | 0.9 | 0.9 | 0.3 | 100.0 | 22.0 | 97.5 | 92.3 | 91.3 | 88.1 |
| hybrid(WDCNN+AdaBN_all_dev) | 0.0 | 0.0 | 0.0 | 5.4 | 56.4 | 10.2 | 1.6 | 23.2 | 96.1 | 18.5 | 35.8 | 40.9 | 27.9 | 28.4 |
| hybrid(WDCNN+AdaBN_commissioning) | 0.3 | 5.0 | 1.0 | 0.0 | 50.3 | 17.5 | 3.7 | 17.7 | 97.8 | 25.4 | 80.3 | 47.6 | 54.5 | 41.5 |

Runtime: 4.0 min.
