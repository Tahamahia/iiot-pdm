"""Reproduce the base paper (WDCNN, Zhang et al. 2017) and re-evaluate it leakage-free.

Experiments
  E1  same-domain: train on D (1+2+3 hp), test on D                      (paper: 100 %)
  E2  cross-load: train on one load, test on another, with/without AdaBN  (paper avg: 90.0 % / 95.9 %)
  E3  noise: E1 models tested on D with white noise, SNR -4..10 dB        (paper Table 4, WDCNN(64))
  E3b noise + AdaBN: as E3, but for each SNR the BN statistics are re-estimated (exact AdaBN) on
      that SNR's noisy test windows, unlabelled, then restored        (paper Table 5). As the paper
      itself says, this needs statistical knowledge of the whole (noisy) test data.
      Noise experiments use 8 seeds (0-7): low-SNR accuracy has a seed SD of 5-6 pp.
  E4  leakage-free (Hendriks et al. 2022): 4 classes, train on one fault size,
      test on the other two (different physical bearings). WDCNN vs physics-informed
      kinematic features.

Results are appended to results/repro/results.jsonl as each run finishes.

Usage:  python scripts/repro_wdcnn.py --data data/cwru --exp E1 E2 E3 E4 --seeds 0 1 2
        python scripts/repro_wdcnn.py --exp E1 E3 E3b --seeds 0 1 2 3 4 5 6 7 --first-kernel 112
                --backend torch --out results/e3_kernel_sweep/results.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pdm.datasets.protocols import (LOADS_WDCNN, SIZES, add_awgn, fault_size_dataset,
                                    wdcnn_dataset)
from pdm.bearing import SKF_6205
from pdm.diagnosis import diagnose
from pdm.dsp.envelope import ses_window
from pdm.dsp.kinematic_features import batch_features

BACKEND = "jax"
FIRST_KERNEL = 64  # width of the first convolution (paper Table 2: 64; Table 4 also reports 16..112)


def model(n_classes, seed, epochs):
    if BACKEND == "torch":
        from pdm.models.wdcnn import WDCNNClassifier
    else:
        from pdm.models.wdcnn_jax import WDCNNClassifier
    return WDCNNClassifier(n_classes, first_kernel=FIRST_KERNEL, epochs=epochs, seed=seed)


def even_kernel(s: str) -> int:
    """First-layer kernel width. Must be even: with stride 16 and padding (k - 16) / 2 per side
    the first layer then outputs (2048 + k - 16 - k) // 16 + 1 = 128 samples for any k, as in
    the paper; an odd k would give 127 and change every later layer's size."""
    k = int(s)
    if k < 2 or k % 2:
        raise argparse.ArgumentTypeError(f"first kernel must be an even integer >= 2, got {s}")
    return k

SNRS = [-4, -2, 0, 2, 4, 6, 8, 10]


def log(out: Path, rec: dict) -> None:
    rec.update(backend=BACKEND, first_kernel=FIRST_KERNEL)
    rec["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec))


def acc(y, p):
    return float(np.mean(y == p))


def per_class_recall(y, p, n):
    return [float(np.mean(p[y == c] == c)) if np.any(y == c) else None for c in range(n)]


def e1_e3(data, seeds, epochs, out, e3=True, e3b=False):
    """E1 (clean test), then per SNR on the same noisy windows: E3 (trained BN statistics) and/or
    E3b (BN statistics re-estimated on that SNR's unlabelled noisy test windows, then restored)."""
    tr, te = wdcnn_dataset(data, [1, 2, 3])
    for seed in seeds:
        t0 = time.time()
        m = model(10, seed, epochs).fit(tr.x, tr.y)
        log(out, {"exp": "E1", "seed": seed, "acc": acc(te.y, m.predict(te.x)), "backend": BACKEND,
                  "n_train": len(tr.y), "n_test": len(te.y), "train_s": round(time.time() - t0, 1)})
        rng = np.random.default_rng(1000 + seed)
        for snr in SNRS:
            xn = add_awgn(te.x, snr, rng)      # same noise draw for E3 and E3b
            if e3:
                log(out, {"exp": "E3", "seed": seed, "snr_db": snr, "acc": acc(te.y, m.predict(xn))})
            if e3b:
                a_bn = acc(te.y, m.adapt_bn(xn).predict(xn))
                m.reset_bn()
                log(out, {"exp": "E3b", "seed": seed, "snr_db": snr, "acc": a_bn, "adabn": "exact"})


def e2(data, seeds, epochs, out):
    sets = {k: wdcnn_dataset(data, [v]) for k, v in LOADS_WDCNN.items()}
    for seed in seeds:
        for src, (tr, _) in sets.items():
            m = model(10, seed, epochs).fit(tr.x, tr.y)
            for tgt, (tr_t, te_t) in sets.items():
                if tgt == src:
                    continue
                a_plain = acc(te_t.y, m.predict(te_t.x))
                # AdaBN: BN statistics re-estimated on unlabelled target-load signals
                a_bn = acc(te_t.y, m.adapt_bn(tr_t.x).predict(te_t.x))
                m.reset_bn()
                log(out, {"exp": "E2", "seed": seed, "pair": f"{src}->{tgt}",
                          "acc": a_plain, "acc_adabn": a_bn})


def physics_rule(split, threshold_db):
    """Training-free envelope diagnosis (Smith & Randall style) of every window."""
    idx = {"Normal": 0, "IR": 1, "OR": 2, "B": 3}
    pred, best = [], []
    for x, rpm in zip(split.x, split.rpm):
        f, s = ses_window(x, 12_000)
        d = diagnose(f, s, SKF_6205.fault_frequencies(float(rpm)), threshold_db)
        pred.append(idx[d.predicted])
        best.append(max(d.scores.values()))
    return np.array(pred), np.array(best)


def e4(data, seeds, epochs, out):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    tr_sets = {s: fault_size_dataset(data, s, part="train") for s in SIZES}
    te_sets = {s: fault_size_dataset(data, s, part="test") for s in SIZES}
    feats = {}
    for s in SIZES:
        feats[("train", s)] = batch_features(tr_sets[s].x, 12_000, tr_sets[s].rpm)
        feats[("test", s)] = batch_features(te_sets[s].x, 12_000, te_sets[s].rpm)
    # threshold of the training-free rule: 99th percentile of the strongest defect evidence
    # on *healthy training* windows; no faulty signal is used anywhere
    healthy = tr_sets[SIZES[0]]
    _, best = physics_rule(type(healthy)(healthy.x[healthy.y == 0], healthy.y[healthy.y == 0],
                                         healthy.rpm[healthy.y == 0], healthy.classes), np.inf)
    thr = float(np.percentile(best, 99))
    rule_pred = {s: physics_rule(te_sets[s], thr)[0] for s in SIZES}
    for seed in seeds:
        for src in SIZES:
            tr = tr_sets[src]
            m = model(4, seed, epochs).fit(tr.x, tr.y)
            models = {
                "kinematic_RF": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
                "kinematic_LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
            }
            for mdl in models.values():
                mdl.fit(feats[("train", src)], tr.y)
            for tgt in SIZES:
                if tgt == src:
                    continue
                te = te_sets[tgt]
                preds = {"WDCNN": m.predict(te.x), "physics_rule": rule_pred[tgt]}
                preds.update({k: v.predict(feats[("test", tgt)]) for k, v in models.items()})
                for name, p in preds.items():
                    log(out, {"exp": "E4", "seed": seed, "pair": f"{src}->{tgt}", "model": name,
                              "acc": acc(te.y, p), "recall": per_class_recall(te.y, p, 4)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cwru")
    ap.add_argument("--exp", nargs="+", default=["E1", "E2", "E3", "E4"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out", default="results/repro/results.jsonl")
    ap.add_argument("--backend", choices=["jax", "torch"], default="jax")
    ap.add_argument("--first-kernel", type=even_kernel, default=64,
                    help="first-layer kernel width (even); passed to both backends")
    a = ap.parse_args()
    global BACKEND, FIRST_KERNEL
    BACKEND, FIRST_KERNEL = a.backend, a.first_kernel
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if "E4" in a.exp:
        e4(a.data, a.seeds, a.epochs, out)
    if "E2" in a.exp:
        e2(a.data, a.seeds, a.epochs, out)
    if {"E1", "E3", "E3b"} & set(a.exp):
        e1_e3(a.data, a.seeds, a.epochs, out, e3="E3" in a.exp, e3b="E3b" in a.exp)


if __name__ == "__main__":
    main()
