"""Diagnostic: batch-averaged (pre-change) vs exact AdaBN on the SAME trained JAX networks (E5).

results/adabn_exact_before_after.md compares two runs. For JAX the committed "before" run was
made on another machine, and its predictions without AdaBN differ slightly from a re-run here
(CPU floating point is not bit-identical across platforms), so that table mixes two effects.
This script separates them. For each seed it trains the E5 WDCNN once, then applies:
  old    the AdaBN of commit 7f06157 (rows shuffled with seed 0, full batches of 500 only, mean of
         per-batch train-mode statistics, unbiased batch variance), re-implemented here verbatim;
  exact  models/wdcnn_jax.exact_adabn_state.
It also records the plain (no AdaBN) predictions. Comparing them with results/repro/e5.jsonl
tests whether JAX reproduces itself on this machine.

Usage:  python scripts/diag_adabn_old_vs_exact.py --out results/repro_torch/diagnostics/adabn_old_vs_exact_jax.jsonl
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

import pdm.models.wdcnn_jax as J

HERE = Path(__file__).resolve().parent


def old_adabn_state(m: J.WDCNNClassifier, x_target, batch=500):
    """AdaBN as in commit 7f06157 (models/wdcnn_jax.WDCNNClassifier.adapt_bn)."""
    x_target = np.asarray(x_target, np.float32)[np.random.default_rng(0).permutation(len(x_target))]
    acc, nbat = None, 0
    for i in range(0, len(x_target) - batch + 1, batch):
        st = J.apply(m.params, m.state, jnp.asarray(x_target[i:i + batch]), True, m.fk)[1]
        st = [(np.asarray(mu), np.asarray(v) * batch / (batch - 1)) for mu, v in st]
        acc = st if acc is None else [(a[0] + b[0], a[1] + b[1]) for a, b in zip(acc, st)]
        nbat += 1
    return {"bn": [{"mean": jnp.asarray(mu / nbat), "var": jnp.asarray(v / nbat)} for mu, v in acc]}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cwru")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("e5", HERE / "e5_unseen_bearing.py")
    e5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e5)
    from pdm.datasets.protocols import CLASSES_4, Split, fault_size_dataset
    parts = [fault_size_dataset(a.data, s, part="train") for s in ("007", "014", "021")]
    keep = [np.ones(len(p.y), bool) if i == 0 else p.y != 0 for i, p in enumerate(parts)]
    tr = Split(np.concatenate([p.x[k] for p, k in zip(parts, keep)]),
               np.concatenate([p.y[k] for p, k in zip(parts, keep)]),
               np.concatenate([p.rpm[k] for p, k in zip(parts, keep)]), CLASSES_4)
    te = e5.fe_split(a.data, "test")
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for seed in a.seeds:
            m = J.WDCNNClassifier(4, seed=seed).fit(tr.x, tr.y)
            preds = {"WDCNN": m.predict(te.x)}
            trained = m.state
            m.state = old_adabn_state(m, te.x); preds["WDCNN+AdaBN_old"] = m.predict(te.x)
            m.state = trained
            m.adapt_bn(te.x); preds["WDCNN+AdaBN_exact"] = m.predict(te.x)
            for name, p in preds.items():
                rec = {"backend": "jax", "model": name, "seed": seed,
                       "recall": [float(np.mean(p[te.y == c] == c)) for c in range(4)]}
                rec["balanced_acc"] = float(np.mean(rec["recall"]))
                f.write(json.dumps(rec) + "\n"); f.flush(); print(json.dumps(rec))


if __name__ == "__main__":
    main()
