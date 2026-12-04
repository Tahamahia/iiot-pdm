| Experiment | Paper (Zhang et al. 2017) | Ours (mean ± sd, 3 seeds) |
|---|---|---|
| E1 same domain (D→D) | 100.0 % | 99.6 ± 0.1 % |
| E2 cross-load, WDCNN | 90.0 % | 94.8 ± 7.3 % |
| E2 cross-load, WDCNN + AdaBN | 95.9 % | 98.4 ± 2.1 % |
| E3 noise, SNR -4 dB | 51.75 % | 26.7 ± 6.9 % |
| E3 noise, SNR -2 dB | 67.15 % | 38.2 ± 4.5 % |
| E3 noise, SNR +0 dB | 82.03 % | 59.9 ± 3.5 % |
| E3 noise, SNR +2 dB | 93.06 % | 75.7 ± 3.1 % |
| E3 noise, SNR +4 dB | 98.07 % | 88.9 ± 1.4 % |
| E3 noise, SNR +6 dB | 99.29 % | 96.8 ± 0.5 % |
| E3 noise, SNR +8 dB | 99.79 % | 98.9 ± 0.3 % |
| E3 noise, SNR +10 dB | 99.81 % | 99.3 ± 0.1 % |

| E4 leakage-free (4 classes) | Accuracy | Healthy | Inner | Outer | Ball |
|---|---|---|---|---|---|
| WDCNN (base paper) | 61.1 ± 14.2 % | 100 % | 48 % | 22 % | 75 % |
| Physics rule (no training) | 58.0 ± 15.9 % | 99 % | 74 % | 59 % | 1 % |
| Physics-guided hybrid (preliminary) | 78.7 ± 16.8 % | 99 % | 79 % | 63 % | 74 % |

| E2 pair | WDCNN | + AdaBN |
|---|---|---|
| A->B | 100.0 % | 100.0 % |
| A->C | 98.0 % | 98.7 % |
| B->A | 98.0 % | 97.3 % |
| B->C | 99.5 % | 100.0 % |
| C->A | 82.8 % | 94.3 % |
| C->B | 90.3 % | 100.0 % |

| E5 unseen fan-end bearings | Balanced accuracy | Healthy | Inner | Outer | Ball |
|---|---|---|---|---|---|
| physics_rule | 46.9 ± 0.0 % | 100 % | 48 % | 40 % | 1 % |
| physics_rule_wrong_geometry | 25.0 ± 0.0 % | 99 % | 0 % | 0 % | 0 % |
| WDCNN | 59.2 ± 0.8 % | 100 % | 94 % | 43 % | 0 % |
| WDCNN+AdaBN | 62.8 ± 0.7 % | 91 % | 88 % | 47 % | 25 % |
| hybrid | 61.6 ± 0.3 % | 100 % | 84 % | 63 % | 0 % |
| hybrid+AdaBN | 64.4 ± 0.4 % | 91 % | 81 % | 60 % | 25 % |
