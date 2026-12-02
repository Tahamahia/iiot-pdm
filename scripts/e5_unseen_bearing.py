"""E5 - confirm the hybrid on bearings that played no part in its design.

Training data: drive-end (DE) bearing faults, all fault sizes, loads 1-3, DE accelerometer
(SKF 6205, 9 balls), plus the first 60 % of the healthy recordings.

Test data: fan-end (FE) bearing faults, measured by the FE accelerometer: a different bearing
model (SKF 6203, 8 balls), different physical specimens, a different sensor and transfer path.
Healthy test windows: the last 40 % of the healthy recordings, FE channel.

Everything about the hybrid (fusion rule, window length, envelope settings) was fixed on DE
data before this script was written; nothing here is tuned. The physics rule uses the FE
bearing's geometry (known from the asset register in any real plant) and a threshold
calibrated on healthy FE *training* windows only. WDCNN is also run with AdaBN on unlabelled
FE signals, as in the base paper.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pdm.bearing import SKF_6203, SKF_6205
from pdm.datasets.cwru import load_record
from pdm.datasets.protocols import CLASSES_4, L_WIN, Split, fault_size_dataset
from pdm.diagnosis import diagnose
from pdm.dsp.envelope import ses_window

IDX = {c: i for i, c in enumerate(CLASSES_4)}


def windows(x, n):
    starts = np.linspace(0, len(x) - L_WIN, n).astype(int)
    return np.stack([x[s:s + L_WIN] for s in starts])


def fe_split(root: str, part: str, n_per_record: int = 220) -> Split:
    """FE-channel windows. part='train': healthy only (first 60 %); part='test': all classes."""
    xs, ys, rs = [], [], []
    for load in (1, 2, 3):
        rec = load_record(Path(root, "Normal", f"Normal_{load}.mat"), channel="FE", target_fs=12_000)
        cut = int(0.6 * len(rec.signal))
        x = rec.signal[:cut] if part == "train" else rec.signal[cut:]
        xs.append(windows(x, n_per_record)); ys += [0] * n_per_record; rs += [rec.rpm] * n_per_record
        if part == "train":
            continue
        for path in sorted(Path(root, "12k_FE").glob(f"*_{load}.mat")):
            rec = load_record(path, channel="FE")
            xs.append(windows(rec.signal, n_per_record))
            ys += [IDX[rec.fault]] * n_per_record
            rs += [rec.rpm] * n_per_record
    return Split(np.concatenate(xs).astype(np.float32), np.array(ys), np.array(rs, np.float32), CLASSES_4)


def physics(split, bearing, thr):
    pred, best = [], []
    for x, rpm in zip(split.x, split.rpm):
        f, s = ses_window(x, 12_000)
        d = diagnose(f, s, bearing.fault_frequencies(float(rpm)), thr)
        pred.append(IDX[d.predicted]); best.append(max(d.scores.values()))
    return np.array(pred), np.array(best)


def hybrid(p_phys, p_cnn):
    return np.where(np.isin(p_phys, [IDX["IR"], IDX["OR"]]), p_phys, p_cnn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cwru")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--backend", choices=["jax", "torch"], default="jax")
    ap.add_argument("--out", default="results/repro/e5.jsonl")
    a = ap.parse_args()
    if a.backend == "torch":
        from pdm.models.wdcnn import WDCNNClassifier
    else:
        from pdm.models.wdcnn_jax import WDCNNClassifier

    # training set: all DE fault sizes together (healthy = first 60 % of each healthy record)
    parts = [fault_size_dataset(a.data, s, part="train") for s in ("007", "014", "021")]
    keep = [np.ones(len(p.y), bool) if i == 0 else p.y != 0 for i, p in enumerate(parts)]  # healthy once
    tr = Split(np.concatenate([p.x[k] for p, k in zip(parts, keep)]),
               np.concatenate([p.y[k] for p, k in zip(parts, keep)]),
               np.concatenate([p.rpm[k] for p, k in zip(parts, keep)]), CLASSES_4)
    te = fe_split(a.data, "test")
    fe_healthy_train = fe_split(a.data, "train")
    thr = float(np.percentile(physics(fe_healthy_train, SKF_6203, np.inf)[1], 99))
    p_phys = physics(te, SKF_6203, thr)[0]
    # control: physics with the WRONG (drive-end) geometry, to show the geometry matters
    p_phys_wrong = physics(te, SKF_6205, thr)[0]

    with open(a.out, "w") as f:
        def log(model, seed, p):
            rec = {"model": model, "seed": seed, "acc": float(np.mean(p == te.y)),
                   "recall": [float(np.mean(p[te.y == c] == c)) for c in range(4)],
                   "n_test": int(len(te.y)), "class_counts": np.bincount(te.y, minlength=4).tolist()}
            rec["balanced_acc"] = float(np.mean(rec["recall"]))
            f.write(json.dumps(rec) + "\n"); f.flush(); print(json.dumps(rec))

        log("physics_rule", -1, p_phys)
        log("physics_rule_wrong_geometry", -1, p_phys_wrong)
        for seed in a.seeds:
            m = WDCNNClassifier(4, epochs=a.epochs, seed=seed).fit(tr.x, tr.y)
            p_cnn = m.predict(te.x)
            p_bn = m.adapt_bn(te.x).predict(te.x)
            log("WDCNN", seed, p_cnn)
            log("WDCNN+AdaBN", seed, p_bn)
            log("hybrid", seed, hybrid(p_phys, p_cnn))
            log("hybrid+AdaBN", seed, hybrid(p_phys, p_bn))


if __name__ == "__main__":
    main()
