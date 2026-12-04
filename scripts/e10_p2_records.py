"""E10 (closing audit): E9's P2 cross-validation re-run with per-record outputs kept.

E9 (scripts/e9_p2_dev_cv.py) stored fold-level metrics only. This script re-runs exactly the same
folds, features, models and seeds (it imports E9's functions) and keeps, per held-out record:
  * LogReg_DAES: predicted class and class probabilities;
  * WDCNN, seeds 0-2: the majority vote of the 2048-sample window predictions (E9's record
    decision) and the mean window softmax (record probability).
It checks that every fold-level balanced accuracy equals the value in e9_p2_dev_cv.jsonl
(reproducibility, 1.5). Final models are not retrained. Used by 1.2 (K002), 1.6 (bootstrap) and C4.

Output: results/phase3/e10_p2_records.jsonl (one row per model x seed x held-out record, plus one
"check" row per fold).

Usage:  python scripts/e10_p2_records.py [--data data/paderborn] [--out results/phase3]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e9_p2_dev_cv import FOLDS, WIN, balance, balanced_acc, evidence   # noqa: E402

from pdm.datasets import paderborn as P                               # noqa: E402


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
    y = np.array([m.label for m in M]); fr = np.array([fold_of[m.bearing] for m in M])
    ident = [{"bearing": m.bearing, "condition": m.condition, "index": m.index, "label": m.label} for m in M]
    e9 = [json.loads(l) for l in open(out / "e9_p2_dev_cv.jsonl")]
    ref = {(r["model"], r["fold"], r["seed"]): r for r in e9 if r["kind"] == "result"}
    setup = e9[0] if e9[0]["kind"] == "setup" else None
    e8 = json.loads(open(out / "e8_remedies.jsonl").readline())
    s_max, eps = e8["slip"]["s_max"], e8["slip"]["eps"]
    rows, checks = [], []

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    with ProcessPoolExecutor(a.jobs) as ex:
        X = np.stack(list(ex.map(evidence, [(m.x, m.rpm, s_max, eps) for m in M], chunksize=8)))
    for k in range(3):
        tr, te = fr != k, fr == k
        sc = StandardScaler().fit(X[tr])
        lr = LogisticRegression(class_weight="balanced", max_iter=5000).fit(sc.transform(X[tr]), y[tr])
        pp = lr.predict_proba(sc.transform(X[te])); p = lr.predict(sc.transform(X[te]))
        ba = balanced_acc(y[te], p)[0]
        checks.append({"model": "LogReg_DAES", "fold": k, "seed": -1, "balanced_acc": ba,
                       "e9": ref[("LogReg_DAES", k, -1)]["balanced_acc_3_record"],
                       "identical": ba == ref[("LogReg_DAES", k, -1)]["balanced_acc_3_record"]})
        for i, pi, ppi in zip(np.flatnonzero(te), p, pp):
            rows.append({"model": "LogReg_DAES", "seed": -1, "fold": k, **ident[i], "pred": int(pi),
                         "proba": [float(v) for v in ppi]})
    print(json.dumps(checks), f"{time.time() - t0:.0f} s", flush=True)

    import torch
    from pdm.models.wdcnn import WDCNNClassifier
    W, wy, wrec = [], [], []
    for i, m in enumerate(M):
        x12 = resample_poly(m.x.astype(np.float64), 3, 16).astype(np.float32)
        n = len(x12) // WIN
        W.append(x12[:n * WIN].reshape(n, WIN)); wy += [m.label] * n; wrec += [i] * n
    W = np.concatenate(W); wy = np.array(wy); wrec = np.array(wrec); wf = fr[wrec]
    for seed in a.seeds:
        for k in range(3):
            idx = balance(np.flatnonzero(wf != k), wy, seed)
            clf = WDCNNClassifier(3, epochs=a.epochs, seed=seed).fit(W[idx], wy[idx])
            te = np.flatnonzero(wf == k)
            clf.model.eval()
            dev = next(clf.model.parameters()).device
            with torch.no_grad():
                logits = np.concatenate([clf.model(torch.as_tensor(W[te[j:j + 512]], device=dev)).cpu().numpy()
                                         for j in range(0, len(te), 512)])
            pw = logits.argmax(1)
            sm = np.exp(logits - logits.max(1, keepdims=True)); sm /= sm.sum(1, keepdims=True)
            recs = np.unique(wrec[te])
            pr = np.array([np.bincount(pw[wrec[te] == r], minlength=3).argmax() for r in recs])
            ba = balanced_acc(y[recs], pr)[0]
            e9v = ref[("WDCNN", k, seed)]["balanced_acc_3_record"]
            checks.append({"model": "WDCNN", "fold": k, "seed": seed, "balanced_acc": ba, "e9": e9v, "identical": ba == e9v,
                           "window_balanced_acc": balanced_acc(wy[te], pw)[0],
                           "e9_window": ref[("WDCNN", k, seed)]["balanced_acc_3_window"]})
            print(json.dumps(checks[-1]), f"{time.time() - t0:.0f} s", flush=True)
            for r, prr in zip(recs, pr):
                rows.append({"model": "WDCNN", "seed": seed, "fold": k, **ident[r], "pred": int(prr),
                             "proba": [float(v) for v in sm[wrec[te] == r].mean(0)],
                             "n_windows": int(np.sum(wrec[te] == r))})
            del clf; torch.cuda.empty_cache()
    with open(out / "e10_p2_records.jsonl", "w") as f:
        f.write(json.dumps({"kind": "setup", "source": "scripts/e9_p2_dev_cv.py functions", "epochs": a.epochs,
                            "seeds": a.seeds, "e9_setup_runtime_s": setup and setup["runtime_s"],
                            "runtime_s": time.time() - t0}) + "\n")
        for c in checks:
            f.write(json.dumps({"kind": "check", **c}) + "\n")
        for r in rows:
            f.write(json.dumps({"kind": "record", **r}) + "\n")
    print("all identical:", all(c["identical"] for c in checks), f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
