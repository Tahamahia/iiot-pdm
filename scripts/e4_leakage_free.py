"""E4 - leakage-free evaluation (fault-size split, Hendriks et al. 2022) with a physics-guided hybrid.

Models compared on identical train/test windows:
  WDCNN         base paper model, trained on one fault size, tested on the other two
  physics_rule  training-free envelope diagnosis; its single threshold is calibrated on
                healthy *training* windows only
  hybrid        decision fusion (preliminary):
                  if the physics rule finds inner- or outer-race evidence -> report it
                  otherwise                                              -> report WDCNN
                Rationale: a peak at BPFO/BPFI is a property of bearing geometry, not of a
                particular specimen, so when it is present it should override a learned
                model; when it is absent (ball faults, weak faults) the learned model decides.
                NOTE: this rule was chosen after an exploratory run on these same CWRU splits
                showed the two models are complementary. Its accuracy here is therefore
                optimistic; it must be confirmed on data that played no part in its design
                (e.g. Paderborn, CWRU fan-end / 48 kHz records) before it is claimed.

Outputs results/repro/e4.jsonl (one line per seed/pair/model) and e4_predictions.npz.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pdm.bearing import SKF_6205
from pdm.datasets.protocols import CLASSES_4, SIZES, fault_size_dataset
from pdm.diagnosis import diagnose
from pdm.dsp.envelope import ses_window

IDX = {c: i for i, c in enumerate(CLASSES_4)}


def physics(split, thr):
    pred, best = [], []
    for x, rpm in zip(split.x, split.rpm):
        f, s = ses_window(x, 12_000)
        d = diagnose(f, s, SKF_6205.fault_frequencies(float(rpm)), thr)
        pred.append(IDX[d.predicted])
        best.append(max(d.scores.values()))
    return np.array(pred), np.array(best)


def hybrid(p_phys, p_cnn):
    use_phys = np.isin(p_phys, [IDX["IR"], IDX["OR"]])
    return np.where(use_phys, p_phys, p_cnn)


def confusion(y, p, n=4):
    m = np.zeros((n, n), int)
    for a, b in zip(y, p):
        m[a, b] += 1
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cwru")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--backend", choices=["jax", "torch"], default="jax")
    ap.add_argument("--out", default="results/repro")
    a = ap.parse_args()
    if a.backend == "torch":
        from pdm.models.wdcnn import WDCNNClassifier
    else:
        from pdm.models.wdcnn_jax import WDCNNClassifier
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "e4.jsonl", "w")

    tr = {s: fault_size_dataset(a.data, s, part="train") for s in SIZES}
    te = {s: fault_size_dataset(a.data, s, part="test") for s in SIZES}
    h = tr[SIZES[0]]
    hx = type(h)(h.x[h.y == 0], h.y[h.y == 0], h.rpm[h.y == 0], h.classes)
    thr = float(np.percentile(physics(hx, np.inf)[1], 99))
    phys = {s: physics(te[s], thr)[0] for s in SIZES}
    saved = {"threshold_db": thr}
    for seed in a.seeds:
        for src in SIZES:
            m = WDCNNClassifier(4, epochs=a.epochs, seed=seed).fit(tr[src].x, tr[src].y)
            for tgt in SIZES:
                if tgt == src:
                    continue
                y = te[tgt].y
                preds = {"WDCNN": m.predict(te[tgt].x), "physics_rule": phys[tgt]}
                preds["hybrid"] = hybrid(preds["physics_rule"], preds["WDCNN"])
                for name, p in preds.items():
                    cm = confusion(y, p)
                    rec = {"seed": seed, "pair": f"{src}->{tgt}", "model": name,
                           "acc": float(np.mean(p == y)),
                           "recall": (np.diag(cm) / cm.sum(1)).round(4).tolist(),
                           "confusion": cm.tolist()}
                    log.write(json.dumps(rec) + "\n")
                    saved[f"{name}_{seed}_{src}_{tgt}"] = p
                saved[f"y_{tgt}"] = y
            log.flush()
            print(f"seed {seed} src {src} done", flush=True)
    np.savez_compressed(out / "e4_predictions.npz", **saved)


if __name__ == "__main__":
    main()
