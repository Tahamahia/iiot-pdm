"""E9 / Part C: protocol P2 (Amendment 1, results/phase3/NOTES.md), Paderborn dev split only.

Bearing-grouped 3-fold cross-validation with the folds fixed in configs/paderborn_p2_folds.json
(fixed before any P2 training). In each fold the model is trained on the other two folds'
bearings (all measurements, all 4 conditions) and evaluated on the held-out bearings. Metric: as
E7/E8, 3-class balanced accuracy (healthy / inner / outer) per measurement (whole record, about 4 s),
plus per-window accuracy for WDCNN. CV mean ± SD over the 3 folds (and over seeds for WDCNN).

Models:
  (i)  WDCNN (3 classes) on E7's input: vibration resampled 64 -> 12 kHz (resample_poly 3/16),
       non-overlapping 2048-sample windows. Seeds 0, 1, 2; 30 epochs; Adam, as all WDCNN runs.
       Class balance: training windows of each class replicated (seeded) up to the largest class.
       Record decision: majority vote of its windows.
  (ii) multinomial logistic regression on the per-channel, per-harmonic DAES evidence of the E8
       pipeline (pdm.dsp.remedies, whole record): for BPFI, BPFO, 2BSF and h = 1, 2, 3, the comb-
       cell value and the slip-aware tooth value (R3; s_max, eps from e8_remedies.jsonl), i.e.
       18 features, standardised on the training folds; class_weight = "balanced"; C = 1 (default,
       not tuned). Its coefficients are the explanation: which channel and harmonic pushes a
       record towards which class.

Final models: trained on all dev bearings and frozen in results/phase3/p2_models/ (WDCNN state
dicts per seed, logistic regression as JSON). The test split is never loaded.

Usage:  python scripts/e9_p2_dev_cv.py [--data data/paderborn] [--out results/phase3] [--epochs 30]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from pdm.bearing import PADERBORN_6203
from pdm.datasets import paderborn as P
from pdm.dsp import remedies as R
from pdm.dsp.daes import DEFECTS

FS = 64_000
WIN = 2048
FOLDS = Path("configs/paderborn_p2_folds.json")
FEATURES = [f"{kind}:{d}:h{h}" for kind in ("cells", "tooth") for d in DEFECTS for h in (1, 2, 3)]


def evidence(args):
    x, rpm, s_max, eps = args
    T, fr = len(x) / FS, rpm / 60
    f, S = R.spectrum(x, FS)
    top = np.searchsorted(f, 25.5 * fr)
    f, S = f[:top], S[:top]
    L = R.log_level(f, S, fr)
    o = PADERBORN_6203.fault_orders()
    return np.concatenate([R.cells_evidence(f, L, fr, o).ravel(), R.tooth_evidence(f, L, fr, o, s_max, eps, T).ravel()])


def balanced_acc(y, p):
    rec = [float(np.mean(p[y == c] == c)) for c in range(3)]
    return float(np.mean(rec)), rec


def balance(idx, y, seed):
    """Indices with every class replicated (random, seeded) up to the largest class."""
    rng = np.random.default_rng(seed)
    n = max(np.sum(y[idx] == c) for c in range(3))
    out = []
    for c in range(3):
        ic = idx[y[idx] == c]
        out.append(np.concatenate([ic, rng.choice(ic, n - len(ic), replace=True)]) if len(ic) < n else ic)
    return np.concatenate(out)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/paderborn")
    ap.add_argument("--out", default="results/phase3")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out); t0 = time.time()
    folds = json.loads(FOLDS.read_text())["folds"]
    fold_of = {b: i for i, f in enumerate(folds) for cls in f.values() for b in cls}
    M = P.load("dev", root=a.data)                                     # never "test"
    listed = [b for f in folds for cls in f.values() for b in cls]
    assert len(listed) == len(set(listed)), "folds must be disjoint (E10 / 1.4)"
    assert set(fold_of) == {m.bearing for m in M}, "every dev bearing must be in exactly one fold"
    assert all(m.fs == FS for m in M), "expected 64 kHz vibration in every measurement (E10 / 1.4)"
    y_rec = np.array([m.label for m in M])
    f_rec = np.array([fold_of[m.bearing] for m in M])
    cond = np.array([m.condition for m in M]); bear = np.array([m.bearing for m in M])
    setup = json.loads(open(out / "e8_remedies.jsonl").readline())
    s_max, eps = setup["slip"]["s_max"], setup["slip"]["eps"]
    rows = []

    def log(r):
        rows.append(r); print(json.dumps({k: v for k, v in r.items() if k != "per_bearing"}), flush=True)

    # ---- (ii) logistic regression on DAES evidence ----------------------------------------------
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    with ProcessPoolExecutor(a.jobs) as ex:
        X = np.stack(list(ex.map(evidence, [(m.x, m.rpm, s_max, eps) for m in M], chunksize=8)))
    print(f"DAES evidence: {time.time() - t0:.0f} s", flush=True)
    for k in range(3):
        tr, te = f_rec != k, f_rec == k
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(class_weight="balanced", max_iter=5000).fit(sc.transform(X[tr]), y_rec[tr])
        p = lr.predict(sc.transform(X[te]))
        ba, rec = balanced_acc(y_rec[te], p)
        log({"model": "LogReg_DAES", "fold": k, "seed": -1, "balanced_acc_3_record": ba, "recall_record": rec,
             "n_eval": np.bincount(y_rec[te], minlength=3).tolist(),
             "per_bearing": {b: float(np.mean(p[bear[te] == b] == y_rec[te][bear[te] == b])) for b in sorted(set(bear[te]))},
             "per_condition": {c: balanced_acc(y_rec[te][cond[te] == c], p[cond[te] == c])[0] for c in sorted(set(cond))}})
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(class_weight="balanced", max_iter=5000).fit(sc.transform(X), y_rec)
    mdir = out / "p2_models"; mdir.mkdir(exist_ok=True)
    lr_json = {"features": FEATURES, "classes": ["healthy", "inner", "outer"], "scaler_mean": sc.mean_.tolist(),
               "scaler_scale": sc.scale_.tolist(), "coef": lr.coef_.tolist(), "intercept": lr.intercept_.tolist(),
               "s_max": s_max, "eps": eps, "trained_on": "all Paderborn dev bearings (P2)"}
    (mdir / "logreg_daes.json").write_text(json.dumps(lr_json, indent=1))

    # ---- (i) WDCNN on Paderborn dev ---------------------------------------------------------------
    import torch
    from pdm.models.wdcnn import WDCNNClassifier
    W, wy, wrec = [], [], []
    for i, m in enumerate(M):
        x12 = resample_poly(m.x.astype(np.float64), 3, 16).astype(np.float32)
        n = len(x12) // WIN
        W.append(x12[:n * WIN].reshape(n, WIN)); wy += [m.label] * n; wrec += [i] * n
    W = np.concatenate(W); wy = np.array(wy); wrec = np.array(wrec); wf = f_rec[wrec]
    print(f"{len(W)} windows of 2048 samples: {time.time() - t0:.0f} s", flush=True)
    for seed in a.seeds:
        for k in range(3):
            idx = balance(np.flatnonzero(wf != k), wy, seed)
            clf = WDCNNClassifier(3, epochs=a.epochs, seed=seed).fit(W[idx], wy[idx])
            te = np.flatnonzero(wf == k)
            pw = clf.predict(W[te])
            recs = np.unique(wrec[te])
            pr = np.array([np.bincount(pw[wrec[te] == r], minlength=3).argmax() for r in recs])
            yr = y_rec[recs]
            ba_w, rec_w = balanced_acc(wy[te], pw)
            ba_r, rec_r = balanced_acc(yr, pr)
            log({"model": "WDCNN", "fold": k, "seed": seed, "balanced_acc_3_record": ba_r, "recall_record": rec_r,
                 "balanced_acc_3_window": ba_w, "recall_window": rec_w, "n_train_windows_balanced": int(len(idx)),
                 "n_eval": np.bincount(yr, minlength=3).tolist(),
                 "per_bearing": {b: float(np.mean(pr[bear[recs] == b] == yr[bear[recs] == b])) for b in sorted(set(bear[recs]))},
                 "per_condition": {c: balanced_acc(yr[cond[recs] == c], pr[cond[recs] == c])[0] for c in sorted(set(cond))}})
            del clf; torch.cuda.empty_cache()
        idx = balance(np.arange(len(W)), wy, seed)                    # final model: all dev bearings
        clf = WDCNNClassifier(3, epochs=a.epochs, seed=seed).fit(W[idx], wy[idx])
        torch.save(clf.model.state_dict(), mdir / f"wdcnn_p2_seed{seed}.pt")
        del clf; torch.cuda.empty_cache()
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(mdir.iterdir())}
    with open(out / "e9_p2_dev_cv.jsonl", "w") as f:
        f.write(json.dumps({"kind": "setup", "folds": folds, "features": FEATURES, "epochs": a.epochs, "seeds": a.seeds,
                            "model_sha256": hashes, "runtime_s": time.time() - t0}) + "\n")
        for r in rows:
            f.write(json.dumps({"kind": "result", **r}) + "\n")
    summary(out, rows, lr_json, hashes, time.time() - t0)
    print((out / "e9_p2_dev_cv.md").read_text(encoding="utf-8"))


def _ms(v):
    return f"{100 * np.mean(v):.1f} ± {100 * np.std(v):.1f}"


def summary(out, rows, lr_json, hashes, runtime):
    L = ["# E9 / P2: bearing-grouped 3-fold CV on the Paderborn dev split (Amendment 1)", "",
         "Generated by `scripts/e9_p2_dev_cv.py` from `e9_p2_dev_cv.jsonl`. Dev split only; folds fixed in "
         "`configs/paderborn_p2_folds.json` before training. P1 (zero-shot) stays the primary protocol. "
         "3-class balanced accuracy per whole record (about 4 s); mean ± SD over folds (WDCNN: over folds x seeds 0-2).",
         f"Runtime {runtime / 60:.1f} min.", "",
         "| Model | balanced acc. per record (%) | recall H / I / O per record (%) | balanced acc. per 0.17-s window (%) | runs |",
         "|---|---|---|---|---|"]
    for name in ("WDCNN", "LogReg_DAES"):
        rr = [r for r in rows if r["model"] == name]
        rec = np.array([r["recall_record"] for r in rr])
        win = _ms([r["balanced_acc_3_window"] for r in rr]) if "balanced_acc_3_window" in rr[0] else "-"
        L.append(f"| {name} | {_ms([r['balanced_acc_3_record'] for r in rr])} | "
                 + " / ".join(f"{100 * v:.1f}" for v in rec.mean(0)) + f" | {win} | {len(rr)} |")
    L += ["", "Per fold (record level, %):", "", "| Model | fold 0 | fold 1 | fold 2 |", "|---|---|---|---|"]
    for name in ("WDCNN", "LogReg_DAES"):
        cells = []
        for k in range(3):
            v = [r["balanced_acc_3_record"] for r in rows if r["model"] == name and r["fold"] == k]
            cells.append(_ms(v) if len(v) > 1 else f"{100 * v[0]:.1f}")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    bs = sorted({b for r in rows for b in r["per_bearing"]})
    L += ["", "Per held-out bearing (record accuracy %, WDCNN mean over seeds):", "",
          "| Model | " + " | ".join(bs) + " |", "|---|" + "---|" * len(bs)]
    for name in ("WDCNN", "LogReg_DAES"):
        acc = {b: np.mean([r["per_bearing"][b] for r in rows if r["model"] == name and b in r["per_bearing"]]) for b in bs}
        L.append(f"| {name} | " + " | ".join(f"{100 * acc[b]:.0f}" for b in bs) + " |")
    co = np.array(lr_json["coef"])
    L += ["", "## Explanation: logistic-regression coefficients of the frozen model (standardised features)", "",
          "| Feature | healthy | inner | outer |", "|---|---|---|---|"]
    for j, f in enumerate(lr_json["features"]):
        L.append(f"| {f} | {co[0, j]:+.2f} | {co[1, j]:+.2f} | {co[2, j]:+.2f} |")
    L += ["", "Frozen models (trained on all dev bearings), `results/phase3/p2_models/`:", ""]
    L += [f"* `{k}` sha256 `{v[:16]}...`" for k, v in hashes.items()]
    (out / "e9_p2_dev_cv.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
