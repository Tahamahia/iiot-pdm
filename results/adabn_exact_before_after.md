# AdaBN: batch-averaged (before) vs exact population statistics (after)

Before: commit `7f06157`. After: working tree. Mean ± seed SD (population) over seeds 0 1 2, in %.
Rows without AdaBN must not change (same training); they check that only AdaBN moved.

| Backend | Metric | Before | After | Change (pp) |
|---|---|---|---|---|
| JAX | E2 A->B + AdaBN | 100.0 ± 0.0 | 100.0 ± 0.0 | +0.0 |
| JAX | E2 A->C + AdaBN | 98.7 ± 0.2 | 98.7 ± 0.2 | +0.0 |
| JAX | E2 B->A + AdaBN | 96.7 ± 0.5 | 96.5 ± 0.7 | -0.1 |
| JAX | E2 B->C + AdaBN | 100.0 ± 0.0 | 100.0 ± 0.0 | +0.0 |
| JAX | E2 C->A + AdaBN | 94.5 ± 1.0 | 94.7 ± 1.0 | +0.1 |
| JAX | E2 C->B + AdaBN | 100.0 ± 0.0 | 100.0 ± 0.0 | +0.0 |
| JAX | E2 cross-load, WDCNN + AdaBN | 98.3 ± 0.2 | 98.3 ± 0.3 | +0.0 |
| JAX | E2 cross-load, WDCNN | 94.2 ± 0.7 | 94.2 ± 0.7 | +0.0 |
| JAX | E5 WDCNN+AdaBN balanced acc | 61.5 ± 2.3 | 61.5 ± 2.5 | +0.0 |
| JAX | E5 WDCNN+AdaBN recall Ball | 21.5 ± 4.7 | 21.8 ± 4.8 | +0.2 |
| JAX | E5 WDCNN+AdaBN recall Healthy | 98.1 ± 1.9 | 98.1 ± 1.8 | +0.1 |
| JAX | E5 WDCNN+AdaBN recall Inner | 85.3 ± 5.9 | 84.9 ± 5.9 | -0.4 |
| JAX | E5 WDCNN+AdaBN recall Outer | 41.2 ± 0.8 | 41.3 ± 0.8 | +0.1 |
| JAX | E5 hybrid+AdaBN balanced acc | 64.3 ± 1.7 | 64.4 ± 1.7 | +0.0 |
| JAX | E5 hybrid+AdaBN recall Ball | 21.4 ± 4.7 | 21.7 ± 4.8 | +0.2 |
| JAX | E5 hybrid+AdaBN recall Healthy | 97.8 ± 1.9 | 97.8 ± 1.8 | +0.1 |
| JAX | E5 hybrid+AdaBN recall Inner | 80.8 ± 2.3 | 80.7 ± 2.1 | -0.0 |
| JAX | E5 hybrid+AdaBN recall Outer | 57.4 ± 0.9 | 57.2 ± 1.0 | -0.1 |
| JAX | E5 WDCNN balanced acc | 59.2 ± 0.8 | 59.2 ± 0.7 | -0.0 |
| JAX | E5 WDCNN recall Ball | 0.1 ± 0.0 | 0.1 ± 0.0 | -0.0 |
| JAX | E5 WDCNN recall Healthy | 100.0 ± 0.0 | 100.0 ± 0.0 | +0.0 |
| JAX | E5 WDCNN recall Inner | 97.6 ± 1.2 | 97.6 ± 1.1 | +0.0 |
| JAX | E5 WDCNN recall Outer | 39.1 ± 2.2 | 39.0 ± 1.9 | -0.1 |
| JAX | E5 hybrid balanced acc | 61.4 ± 0.6 | 61.3 ± 0.5 | -0.1 |
| JAX | E5 hybrid recall Ball | 0.1 ± 0.0 | 0.1 ± 0.0 | -0.0 |
| JAX | E5 hybrid recall Healthy | 99.7 ± 0.0 | 99.7 ± 0.0 | +0.0 |
| JAX | E5 hybrid recall Inner | 85.6 ± 0.6 | 85.5 ± 0.5 | -0.1 |
| JAX | E5 hybrid recall Outer | 60.2 ± 1.9 | 60.1 ± 1.7 | -0.1 |
| PyTorch | E2 A->B + AdaBN | 100.0 ± 0.0 | 100.0 ± 0.0 | +0.0 |
| PyTorch | E2 A->C + AdaBN | 98.7 ± 0.4 | 98.7 ± 0.4 | +0.0 |
| PyTorch | E2 B->A + AdaBN | 97.3 ± 0.5 | 97.3 ± 0.5 | +0.0 |
| PyTorch | E2 B->C + AdaBN | 100.0 ± 0.0 | 100.0 ± 0.0 | +0.0 |
| PyTorch | E2 C->A + AdaBN | 94.3 ± 0.8 | 94.3 ± 0.8 | +0.0 |
| PyTorch | E2 C->B + AdaBN | 100.0 ± 0.0 | 100.0 ± 0.0 | +0.0 |
| PyTorch | E2 cross-load, WDCNN + AdaBN | 98.4 ± 0.2 | 98.4 ± 0.2 | +0.0 |
| PyTorch | E2 cross-load, WDCNN | 94.8 ± 2.1 | 94.8 ± 2.1 | +0.0 |
| PyTorch | E5 WDCNN+AdaBN balanced acc | 62.8 ± 0.7 | 62.8 ± 0.7 | +0.0 |
| PyTorch | E5 WDCNN+AdaBN recall Ball | 24.9 ± 8.1 | 25.2 ± 8.0 | +0.3 |
| PyTorch | E5 WDCNN+AdaBN recall Healthy | 91.5 ± 6.5 | 91.4 ± 6.6 | -0.2 |
| PyTorch | E5 WDCNN+AdaBN recall Inner | 88.1 ± 6.4 | 88.0 ± 6.5 | -0.1 |
| PyTorch | E5 WDCNN+AdaBN recall Outer | 46.8 ± 3.9 | 46.8 ± 3.9 | -0.0 |
| PyTorch | E5 hybrid+AdaBN balanced acc | 64.3 ± 0.4 | 64.4 ± 0.4 | +0.0 |
| PyTorch | E5 hybrid+AdaBN recall Ball | 24.8 ± 8.1 | 25.0 ± 7.9 | +0.3 |
| PyTorch | E5 hybrid+AdaBN recall Healthy | 91.2 ± 6.5 | 91.1 ± 6.6 | -0.2 |
| PyTorch | E5 hybrid+AdaBN recall Inner | 81.2 ± 3.0 | 81.2 ± 3.0 | +0.0 |
| PyTorch | E5 hybrid+AdaBN recall Outer | 60.2 ± 2.5 | 60.2 ± 2.5 | -0.0 |
| PyTorch | E5 WDCNN balanced acc | 59.2 ± 0.8 | 59.2 ± 0.8 | +0.0 |
| PyTorch | E5 WDCNN recall Ball | 0.3 ± 0.2 | 0.3 ± 0.2 | +0.0 |
| PyTorch | E5 WDCNN recall Healthy | 100.0 ± 0.0 | 100.0 ± 0.0 | +0.0 |
| PyTorch | E5 WDCNN recall Inner | 93.5 ± 4.2 | 93.5 ± 4.2 | +0.0 |
| PyTorch | E5 WDCNN recall Outer | 43.1 ± 1.5 | 43.1 ± 1.5 | +0.0 |
| PyTorch | E5 hybrid balanced acc | 61.6 ± 0.3 | 61.6 ± 0.3 | +0.0 |
| PyTorch | E5 hybrid recall Ball | 0.3 ± 0.2 | 0.3 ± 0.2 | +0.0 |
| PyTorch | E5 hybrid recall Healthy | 99.7 ± 0.0 | 99.7 ± 0.0 | +0.0 |
| PyTorch | E5 hybrid recall Inner | 83.5 ± 1.9 | 83.5 ± 1.9 | +0.0 |
| PyTorch | E5 hybrid recall Outer | 63.0 ± 1.2 | 63.0 ± 1.2 | +0.0 |
