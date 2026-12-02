| Experiment | Paper (Zhang et al. 2017) | Ours (mean ± sd, 3 seeds) |
|---|---|---|
| E1 same domain (D→D) | 100.0 % | 99.8 ± 0.1 % |
| E2 cross-load, WDCNN | 90.0 % | 93.7 ± 7.4 % |
| E2 cross-load, WDCNN + AdaBN | 95.9 % | 98.2 ± 2.8 % |
| E3 noise, SNR -4 dB | 51.75 % | 34.4 ± 2.6 % |
| E3 noise, SNR -2 dB | 67.15 % | 50.8 ± 6.6 % |
| E3 noise, SNR +0 dB | 82.03 % | 66.5 ± 6.0 % |
| E3 noise, SNR +2 dB | 93.06 % | 82.8 ± 3.1 % |
| E3 noise, SNR +4 dB | 98.07 % | 95.6 ± 1.3 % |
| E3 noise, SNR +6 dB | 99.29 % | 98.9 ± 0.3 % |
| E3 noise, SNR +8 dB | 99.79 % | 99.2 ± 0.1 % |
| E3 noise, SNR +10 dB | 99.81 % | 99.4 ± 0.1 % |

| E4 leakage-free (4 classes) | Accuracy | Healthy | Inner | Outer | Ball |
|---|---|---|---|---|---|
| WDCNN (base paper) | 60.6 ± 13.4 % | 100 % | 49 % | 20 % | 74 % |
| Physics rule (no training) | 58.0 ± 15.9 % | 99 % | 74 % | 59 % | 1 % |
| Physics-guided hybrid (preliminary) | 78.6 ± 16.6 % | 99 % | 80 % | 63 % | 73 % |

| E2 pair | WDCNN | + AdaBN |
|---|---|---|
| A->B | 100.0 % | 100.0 % |
| A->C | 98.7 % | 99.3 % |
| B->A | 97.9 % | 97.6 % |
| B->C | 95.5 % | 99.9 % |
| C->A | 80.5 % | 92.5 % |
| C->B | 89.7 % | 99.9 % |

| E5 unseen fan-end bearings | Balanced accuracy | Healthy | Inner | Outer | Ball |
|---|---|---|---|---|---|
| physics_rule | 46.9 ± 0.0 % | 100 % | 48 % | 40 % | 1 % |
| physics_rule_wrong_geometry | 25.0 ± 0.0 % | 99 % | 0 % | 0 % | 0 % |
| WDCNN | 62.2 ± 2.7 % | 100 % | 85 % | 64 % | 0 % |
| WDCNN+AdaBN | 63.8 ± 4.2 % | 87 % | 92 % | 53 % | 24 % |
| hybrid | 64.0 ± 0.9 % | 100 % | 80 % | 76 % | 0 % |
| hybrid+AdaBN | 64.7 ± 3.0 % | 87 % | 84 % | 65 % | 24 % |
