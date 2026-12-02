# E6 - Phase 3a development results (CWRU fault-size splits only)

| Model | Accuracy (4 cl.) | Healthy | Inner | Outer | Ball |
|---|---|---|---|---|---|
| SHD_shared (discriminative, 0.17 s) | 50.1 ± 13.6 % | 55 % | 73 % | 36 % | 37 % |
| SHD_unshared (discriminative, 0.17 s) | 39.3 ± 14.0 % | 51 % | 63 % | 11 % | 31 % |

| Decision interval | Model | Balanced 4 cl. | Balanced 3 cl. (N/IR/OR) | Healthy | Inner | Outer | Ball |
|---|---|---|---|---|---|---|---|
| 0.17 s | WDCNN | 61.8 % | 56.1 % | 100 % | 46 % | 22 % | 79 % |
| 0.17 s | physics_rule | 58.0 % | 77.1 % | 99 % | 74 % | 59 % | 1 % |
| 0.17 s | hybrid | 79.8 % | 80.4 % | 99 % | 79 % | 63 % | 78 % |
| 0.17 s | DAES_comb_calibrated | 59.9 % | 77.0 % | 100 % | 69 % | 62 % | 9 % |
| 0.34 s | WDCNN | 61.4 % | 56.4 % | 100 % | 47 % | 22 % | 77 % |
| 0.34 s | physics_rule | 56.3 % | 75.1 % | 100 % | 68 % | 57 % | 0 % |
| 0.34 s | hybrid | 81.0 % | 82.4 % | 100 % | 85 % | 62 % | 77 % |
| 0.34 s | DAES_comb_calibrated | 63.7 % | 79.6 % | 100 % | 71 % | 68 % | 16 % |
| 0.68 s | WDCNN | 61.7 % | 56.0 % | 100 % | 46 % | 22 % | 79 % |
| 0.68 s | physics_rule | 60.4 % | 80.5 % | 100 % | 76 % | 65 % | 0 % |
| 0.68 s | hybrid | 81.1 % | 81.9 % | 100 % | 80 % | 66 % | 79 % |
| 0.68 s | DAES_comb_calibrated | 64.3 % | 79.4 % | 100 % | 72 % | 67 % | 19 % |
| 1.00 s | WDCNN | 61.5 % | 56.0 % | 100 % | 46 % | 22 % | 78 % |
| 1.00 s | physics_rule | 58.9 % | 78.5 % | 100 % | 71 % | 65 % | 0 % |
| 1.00 s | hybrid | 80.0 % | 80.4 % | 100 % | 76 % | 66 % | 79 % |
| 1.00 s | DAES_comb_calibrated | 68.9 % | 83.3 % | 83 % | 100 % | 67 % | 26 % |
