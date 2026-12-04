"""E7 - Phase 3b: train on CWRU drive end only, evaluate on the Paderborn DEVELOPMENT split.

The Paderborn test split is never loaded here (pdm.datasets.paderborn keeps it locked). No
setting in this script was chosen from these numbers: they are reported first, before anything
is changed.

Data (configs/paderborn_split.json, dev part): healthy K001-K003, artificial outer-race KA01, KA03,
KA05-KA07, KA09, artificial inner-race KI01, KI03, KI05, KI07, KI08. Four operating conditions.
  calibration (commissioning baseline, no fault labels): measurements 1-12 of each dev healthy
      bearing in every condition;
  evaluation: healthy measurements 13-20, and every measurement of the artificial bearings.

Decision intervals of 0.17, 0.34, 0.68 and 1.0 s (2048, 4096, 8192 and 12000 samples at 12 kHz,
as in E6). Each measurement is tiled into consecutive non-overlapping intervals.
  a. DAES comb rule (pdm.daes_rule, unchanged): PADERBORN_6203, native 64 kHz, the window's mean
     measured shaft speed. The DAES is computed over the whole interval, so physics integrates over
     it. One calibration is pooled over the four conditions: windows of the interval length,
     taken every quarter interval from the calibration measurements, as in E6 Part B.
  b. WDCNN, torch, seeds 0 1 2, trained on the E5 training set (CWRU drive end, all fault sizes,
     4 classes). Paderborn input is resampled 64 -> 12 kHz with scipy.signal.resample_poly
     (3/16, polyphase FIR with an anti-aliasing low-pass) and cut into 2048-sample windows. The
     window predictions inside an interval are combined by majority vote (ties go to the lower
     class index, as in E6 Part C). Four variants:
       plain
       scaled              input x s, s = RMS of the CWRU healthy training windows / RMS of the
                           Paderborn calibration windows (one number, reported)
       AdaBN all dev       exact AdaBN on ALL unlabelled dev windows (calibration and evaluation):
                           uses unlabelled target data, including faulty
       AdaBN commissioning exact AdaBN on the calibration windows only (healthy target data, no
                           labels)
     The AdaBN variants use the unscaled input.
  c. Hybrid for each WDCNN variant: where the DAES rule says inner or outer race, its decision
     overrides WDCNN; otherwise the WDCNN vote stands.

Metric: 3-class balanced accuracy (healthy / inner / outer), the mean of the three recalls over
the evaluation intervals. A "ball" prediction is always wrong. Also per-class recall, the share
of "ball" predictions, balanced accuracy per operating condition, and accuracy per bearing.
WDCNN values are mean ± SD over seeds; the DAES rule has no seed.

Outputs: results/phase3/e7_dev.jsonl, e7_dev_summary.md, fig10_paderborn_dev.(png|pdf)
Usage:  python scripts/e7_paderborn_dev.py [--data data/paderborn] [--cwru data/cwru] [--seeds 0 1 2]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from pdm.bearing import PADERBORN_6203
from pdm.daes_rule import CombRule, comb
from pdm.datasets import paderborn as P
from pdm.dsp.daes import daes

FS_P, FS_C, WIN = 64_000, 12_000, 2048
INTERVALS = (2048, 4096, 8192, 12000)          # samples at 12 kHz: 0.17, 0.34, 0.68, 1.0 s
N_CAL = 12                                       # healthy measurements 1..12 = calibration
CLS3 = ["healthy", "inner", "outer"]
VARIANTS = [("WDCNN", "plain"), ("WDCNN_scaled", "scaled"),
            ("WDCNN+AdaBN_all_dev", "AdaBN on all unlabelled dev windows (uses unlabelled target data, including faulty)"),
            ("WDCNN+AdaBN_commissioning", "AdaBN on the calibration windows only (healthy target data, no labels)")]


def l64(L12: int) -> int:
    return int(round(L12 / FS_C * FS_P))


def _comb_segments(args):
    """Comb evidence of the given 64-kHz segments of one measurement (worker process)."""
    x, rpm, starts, L = args
    return np.array([comb(daes(x[s:s + L], FS_P, rpm, PADERBORN_6203)) for s in starts])


def n_intervals(m, L12):
    return min(len(m.x) // l64(L12), (len(m.x) * 3 // 16) // L12)


def e5_training_set(cwru):
    from pdm.datasets.protocols import CLASSES_4, Split, fault_size_dataset
    parts = [fault_size_dataset(cwru, s, part="train") for s in ("007", "014", "021")]
    keep = [np.ones(len(p.y), bool) if i == 0 else p.y != 0 for i, p in enumerate(parts)]
    return Split(np.concatenate([p.x[k] for p, k in zip(parts, keep)]),
                 np.concatenate([p.y[k] for p, k in zip(parts, keep)]),
                 np.concatenate([p.rpm[k] for p, k in zip(parts, keep)]), CLASSES_4)


def windows12(x12):
    n = len(x12) // WIN
    return x12[:n * WIN].reshape(n, WIN)


def vote(p_win, L12, K):
    """Majority vote of the 2048-sample window predictions fully inside each of K intervals."""
    out = []
    for k in range(K):
        j0, j1 = -(-k * L12 // WIN), ((k + 1) * L12) // WIN      # windows [j0, j1) inside interval k
        out.append(np.bincount(p_win[j0:j1], minlength=4).argmax())
    return np.array(out)


def scores(y, p, cond, bearing):
    """3-class metrics of interval predictions p (labels y in 0..2; p may be 3 = ball)."""
    rec = [float(np.mean(p[y == c] == c)) for c in range(3)]
    per_cond = {}
    for c in sorted(set(cond)):
        k = cond == c
        per_cond[c] = float(np.mean([np.mean(p[k & (y == j)] == j) for j in range(3)]))
    per_b = {b: float(np.mean(p[bearing == b] == y[bearing == b])) for b in sorted(set(bearing))}
    return {"recall": rec, "balanced_acc_3": float(np.mean(rec)), "pred_ball_frac": float(np.mean(p == 3)),
            "n_per_class": [int((y == c).sum()) for c in range(3)], "per_condition": per_cond,
            "per_bearing": per_b}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/paderborn")
    ap.add_argument("--cwru", default="data/cwru")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out", default="results/phase3")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    M = P.load("dev", root=a.data)                                  # never "test"
    assert M and all(m.fs == FS_P for m in M), "expected 64 kHz vibration in every measurement"
    cal = [m for m in M if m.label == 0 and m.index <= N_CAL]
    ev = [m for m in M if not (m.label == 0 and m.index <= N_CAL)]
    print(f"{len(M)} dev measurements: {len(cal)} calibration, {len(ev)} evaluation "
          f"({sum(m.label == 0 for m in ev)} healthy)", flush=True)
    rows = []

    def log(r):
        rows.append(r); print(json.dumps({k: v for k, v in r.items() if k not in ("per_bearing",)}), flush=True)

    # ---- a. DAES comb rule, per interval length -------------------------------------------
    phys = {}
    with ProcessPoolExecutor(a.workers) as pool:
        for L12 in INTERVALS:
            L = l64(L12)
            step = max(L // 4, 512)
            cal_ev = np.concatenate(list(pool.map(_comb_segments, [
                (m.x, m.rpm, range(0, len(m.x) - L + 1, step), L) for m in cal])))
            rule = CombRule(99).fit(cal_ev)
            ev_comb = list(pool.map(_comb_segments, [
                (m.x, m.rpm, [k * L for k in range(n_intervals(m, L12))], L) for m in ev]))
            phys[L12] = [rule.predict(c) for c in ev_comb]
            log({"part": "setup", "model": "DAES_comb", "interval_samples_12k": L12, "interval_s": L12 / FS_C,
                 "interval_samples_64k": L, "threshold_z": rule.threshold, "n_calibration_windows": len(cal_ev),
                 "calibration_step_64k": step})
            print(f"  DAES L={L12}: {time.time() - t0:.0f} s", flush=True)

    # labels / bookkeeping per interval
    meta = {}
    for L12 in INTERVALS:
        K = [n_intervals(m, L12) for m in ev]
        meta[L12] = (np.concatenate([[m.label] * k for m, k in zip(ev, K)]),
                     np.concatenate([[m.condition] * k for m, k in zip(ev, K)]),
                     np.concatenate([[m.bearing] * k for m, k in zip(ev, K)]), K)
        y, cond, bear, _ = meta[L12]
        log({"part": "E7", "model": "DAES_comb", "seed": -1, "interval_s": L12 / FS_C,
             **scores(y, np.concatenate(phys[L12]), cond, bear)})

    # ---- b./c. WDCNN variants and hybrids --------------------------------------------------
    import torch
    from pdm.models.wdcnn import WDCNNClassifier
    x12 = {id(m): resample_poly(m.x.astype(np.float64), 3, 16).astype(np.float32) for m in M}
    W_cal = np.concatenate([windows12(x12[id(m)]) for m in cal])
    W_ev = [windows12(x12[id(m)]) for m in ev]
    W_all = np.concatenate([W_cal] + W_ev)
    tr = e5_training_set(a.cwru)
    rms_cwru = float(np.sqrt(np.mean(tr.x[tr.y == 0].astype(np.float64) ** 2)))
    rms_pad = float(np.sqrt(np.mean(W_cal.astype(np.float64) ** 2)))
    scale = rms_cwru / rms_pad
    log({"part": "setup", "model": "WDCNN_scaled", "rms_cwru_healthy_train": rms_cwru,
         "rms_paderborn_calibration": rms_pad, "scale_factor": scale,
         "n_calibration_windows_12k": len(W_cal), "n_all_dev_windows_12k": len(W_all),
         "resampling": "scipy.signal.resample_poly(x, 3, 16)"})
    X_ev = np.concatenate(W_ev)
    splits = np.cumsum([len(w) for w in W_ev])[:-1]
    for seed in a.seeds:
        m = WDCNNClassifier(4, epochs=a.epochs, seed=seed).fit(tr.x, tr.y)
        preds = {"WDCNN": m.predict(X_ev), "WDCNN_scaled": m.predict(X_ev * scale)}
        preds["WDCNN+AdaBN_all_dev"] = m.adapt_bn(W_all).predict(X_ev); m.reset_bn()
        preds["WDCNN+AdaBN_commissioning"] = m.adapt_bn(W_cal).predict(X_ev); m.reset_bn()
        print(f"  seed {seed} trained and predicted: {time.time() - t0:.0f} s", flush=True)
        for name, p in preds.items():
            per_meas = np.split(p, splits)
            for L12 in INTERVALS:
                y, cond, bear, K = meta[L12]
                pv = np.concatenate([vote(pm, L12, k) for pm, k in zip(per_meas, K)])
                ph = np.concatenate(phys[L12])
                hy = np.where(np.isin(ph, [1, 2]), ph, pv)
                log({"part": "E7", "model": name, "seed": seed, "interval_s": L12 / FS_C, **scores(y, pv, cond, bear)})
                log({"part": "E7", "model": f"hybrid({name})", "seed": seed, "interval_s": L12 / FS_C,
                     **scores(y, hy, cond, bear)})
        del m; torch.cuda.empty_cache()
    with open(out / "e7_dev.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary(rows, out, time.time() - t0)
    figure(rows, out)


def _agg(rows, model, interval, key, sub=None):
    rs = [r for r in rows if r["part"] == "E7" and r["model"] == model and abs(r["interval_s"] - interval) < 1e-9]
    v = np.array([(r[key][sub] if sub is not None else r[key]) for r in rs], float) * 100
    return v


def _ms(v, sd=True):
    return f"{v.mean():.1f} ± {v.std():.1f}" if sd and len(v) > 1 else f"{v.mean():.1f}"


def summary(rows, out, runtime_s):
    models = ["DAES_comb"] + [v for v, _ in VARIANTS] + [f"hybrid({v})" for v, _ in VARIANTS]
    ivals = [L / FS_C for L in INTERVALS]
    st = {r["model"]: r for r in rows if r["part"] == "setup" and r["model"] == "WDCNN_scaled"}["WDCNN_scaled"]
    thr = {round(r["interval_s"], 3): r["threshold_z"] for r in rows if r["part"] == "setup" and r["model"] == "DAES_comb"}
    any_r = next(r for r in rows if r["part"] == "E7")
    lines = [
        "# E7 - CWRU-trained models on the Paderborn development split (dev only; test split locked)",
        "",
        "Trained on CWRU drive end only (E5 training set). Paderborn dev: healthy K001-K003; artificial outer "
        "race KA01, KA03, KA05, KA06, KA07, KA09; artificial inner race KI01, KI03, KI05, KI07, KI08; four "
        "operating conditions. Calibration (no fault labels): healthy measurements 1-12 per bearing and "
        "condition. Evaluation: healthy measurements 13-20 and all measurements of the artificial bearings. "
        f"Evaluation intervals per class (healthy / inner / outer) at 0.17 s: {any_r['n_per_class']}.",
        "",
        "Metric: 3-class balanced accuracy (healthy / inner / outer); a \"ball\" prediction counts as wrong. "
        "WDCNN and hybrids: mean ± SD over seeds 0 1 2 (PyTorch); the DAES rule has no seed.",
        f"Scale factor (RMS of CWRU healthy training windows / RMS of Paderborn calibration windows): "
        f"**{st['scale_factor']:.4g}** ({st['rms_cwru_healthy_train']:.4g} / {st['rms_paderborn_calibration']:.4g}).",
        "DAES rule thresholds (99th percentile of the calibration max-z, pooled over conditions): "
        + ", ".join(f"{k:.2f} s: {v:.2f}" for k, v in sorted(thr.items())) + ".",
        "",
        "Variants: " + "; ".join(f"`{v}` = {d}" for v, d in VARIANTS) + ". Hybrid = the DAES rule's "
        "inner/outer decision overrides WDCNN, otherwise the WDCNN vote.",
        "No setting was chosen or changed because of these numbers.",
        "",
        "## Overall",
        "",
        "| Interval | Model | Balanced 3 cl. | Healthy | Inner | Outer | Predicted ball |",
        "|---|---|---|---|---|---|---|",
    ]
    for t in ivals:
        for mo in models:
            b = _agg(rows, mo, t, "balanced_acc_3")
            if not len(b):
                continue
            rc = [_agg(rows, mo, t, "recall", c) for c in range(3)]
            ball = _agg(rows, mo, t, "pred_ball_frac")
            lines.append(f"| {t:.2f} s | {mo} | {_ms(b)} % | " + " | ".join(f"{_ms(v)} %" for v in rc)
                         + f" | {_ms(ball)} % |")
    conds = sorted(any_r["per_condition"])
    lines += ["", "## Balanced 3-class accuracy per operating condition (%)", "",
              "| Interval | Model | " + " | ".join(conds) + " |", "|---|---|" + "---|" * len(conds)]
    for t in ivals:
        for mo in models:
            if not len(_agg(rows, mo, t, "balanced_acc_3")):
                continue
            lines.append(f"| {t:.2f} s | {mo} | " + " | ".join(_ms(_agg(rows, mo, t, "per_condition", c))
                                                             for c in conds) + " |")
    bears = list(any_r["per_bearing"])
    order = sorted(bears, key=lambda b: (b[:2] != "K0", b[:2] == "KA", b))
    for t in (ivals[0], ivals[-1]):
        lines += ["", f"## Accuracy per bearing at {t:.2f} s (%; healthy bearings: measurements 13-20 only)", "",
                  "| Model | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
        for mo in models:
            if not len(_agg(rows, mo, t, "balanced_acc_3")):
                continue
            lines.append(f"| {mo} | " + " | ".join(_ms(_agg(rows, mo, t, "per_bearing", b), sd=False)
                                                 for b in order) + " |")
    lines += ["", f"Runtime: {runtime_s / 60:.1f} min."]
    (out / "e7_dev_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def figure(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    COL = {"WDCNN": "#257de0", "WDCNN_scaled": "#8e44ad", "WDCNN+AdaBN_all_dev": "#c0392b",
           "WDCNN+AdaBN_commissioning": "#00b894"}
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    ivals = [L / FS_C for L in INTERVALS]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), sharey=True)
    d = [_agg(rows, "DAES_comb", t, "balanced_acc_3").mean() for t in ivals]
    for ax, (pre, title) in zip(axes, [("", "WDCNN (vote over the interval)"),
                                       ("hybrid(", "Hybrid: DAES inner/outer overrides WDCNN")]):
        ax.plot(ivals, d, color="#f47230", lw=2, marker="D", ms=4, label="DAES comb rule (physics)")
        for v, _ in VARIANTS:
            name = f"hybrid({v})" if pre else v
            m = np.array([_agg(rows, name, t, "balanced_acc_3").mean() for t in ivals])
            s = np.array([_agg(rows, name, t, "balanced_acc_3").std() for t in ivals])
            ax.errorbar(ivals, m, yerr=s, color=COL[v], lw=1.6, marker="o", ms=3.5, capsize=2, label=v)
        ax.axhline(100 / 3, color=INK2, lw=0.8, ls=":")
        ax.set_title(title, loc="left", fontsize=8.5, color=INK)
        ax.set_xlabel("Decision interval (s)")
        ax.set_xticks(ivals, [f"{t:.2f}" for t in ivals])
    axes[0].set_ylabel("Balanced accuracy, 3 classes (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("E7: trained on CWRU, evaluated on the Paderborn development split (dev only)",
                 x=0.01, ha="left", fontsize=9, color=INK)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out / "fig10_paderborn_dev.png", dpi=220, bbox_inches="tight")
    fig.savefig(out / "fig10_paderborn_dev.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
