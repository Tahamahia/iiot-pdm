| Experiment | Paper (Zhang et al. 2017) | Ours (mean ± sd, 3 seeds) |
|---|---|---|
| E1 same domain (D→D) | 100.0 % | 99.7 ± 0.1 % |
| E2 cross-load, WDCNN | 90.0 % | 94.2 ± 7.0 % |
| E2 cross-load, WDCNN + AdaBN | 95.9 % | 98.3 ± 2.1 % |
| E3 noise, SNR -4 dB | 51.75 % | 26.7 ± 7.6 % |
| E3 noise, SNR -2 dB | 67.15 % | 49.3 ± 4.2 % |
| E3 noise, SNR +0 dB | 82.03 % | 66.7 ± 2.3 % |
| E3 noise, SNR +2 dB | 93.06 % | 77.6 ± 0.5 % |
| E3 noise, SNR +4 dB | 98.07 % | 89.3 ± 0.9 % |
| E3 noise, SNR +6 dB | 99.29 % | 96.5 ± 0.6 % |
| E3 noise, SNR +8 dB | 99.79 % | 98.6 ± 0.1 % |
| E3 noise, SNR +10 dB | 99.81 % | 99.2 ± 0.1 % |

| E4 leakage-free (4 classes) | Accuracy | Healthy | Inner | Outer | Ball |
|---|---|---|---|---|---|
| WDCNN (base paper) | 61.8 ± 14.5 % | 100 % | 46 % | 22 % | 79 % |
| Physics rule (no training) | 58.0 ± 15.9 % | 99 % | 74 % | 59 % | 1 % |
| Physics-guided hybrid (preliminary) | 79.8 ± 17.1 % | 99 % | 79 % | 63 % | 78 % |

| E2 pair | WDCNN | + AdaBN |
|---|---|---|
| A->B | 100.0 % | 100.0 % |
| A->C | 98.7 % | 98.7 % |
| B->A | 96.5 % | 96.5 % |
| B->C | 99.7 % | 100.0 % |
| C->A | 81.2 % | 94.7 % |
| C->B | 89.1 % | 100.0 % |

| E5 unseen fan-end bearings | Balanced accuracy | Healthy | Inner | Outer | Ball |
|---|---|---|---|---|---|
| physics_rule | 46.9 ± 0.0 % | 100 % | 48 % | 40 % | 1 % |
| physics_rule_wrong_geometry | 25.0 ± 0.0 % | 99 % | 0 % | 0 % | 0 % |
| WDCNN | 59.2 ± 0.7 % | 100 % | 98 % | 39 % | 0 % |
| WDCNN+AdaBN | 61.5 ± 2.5 % | 98 % | 85 % | 41 % | 22 % |
| hybrid | 61.3 ± 0.5 % | 100 % | 86 % | 60 % | 0 % |
| hybrid+AdaBN | 64.4 ± 1.7 % | 98 % | 81 % | 57 % | 22 % |
