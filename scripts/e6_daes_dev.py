"""E6 - Phase 3a, development set only (CWRU drive end, fault-size splits as in E4).

Nothing here touches the test sets (CWRU fan end, Paderborn real damages).

Part A  Shared Harmonic Detector (SHD) on DAES, trained discriminatively on one fault size,
        tested on the other two (6 pairs x 3 seeds), shared vs unshared detector.
Part B  Training-free comb rule on DAES, detection threshold calibrated on healthy
        *training* windows only (99th percentile of per-channel z-scores), typing by the
        strongest channel. Evaluated for decision intervals of 0.17 / 0.34 / 0.68 / 1.0 s,
        where the DAES is computed over the whole interval (true integration).
Part C  WDCNN, physics rule and hybrid from E4 (saved window predictions), aggregated over the
        same decision intervals by majority vote.

Outputs results/phase3/e6_dev.jsonl, e6_dev_summary.md, fig8_decision_interval.(png|pdf)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pdm.bearing import SKF_6205
from pdm.datasets.protocols import CLASSES_4, L_WIN, SIZES, _signal, fault_size_dataset
from pdm.dsp.daes import daes, daes_batch, harmonic_index

INTERVALS = (2048, 4096, 8192, 12000)
FS = 12_000


def comb(D: np.ndarray) -> np.ndarray:
    """Comb evidence per channel: mean over h = 1..3 of the largest DAES value within
    +/-(1+h) cells of u = h. Shape (..., 3)."""
    out = []
    for h in (1, 2, 3):
        c, w = harmonic_index(h), 1 + h
        out.append(D[..., c - w:c + w + 1].max(-1))
    return np.mean(out, 0)


def rec_name(cls: str, size: str) -> str:
    return "Normal" if cls == "Normal" else (f"OR{size}@6" if cls == "OR" else f"{cls}{size}")


def part_a(root, seeds, log):
    from pdm.models.harmonic_net_jax import HarmonicNetClassifier
    tr = {s: fault_size_dataset(root, s, part="train") for s in SIZES}
    te = {s: fault_size_dataset(root, s, part="test") for s in SIZES}
    Dtr = {s: daes_batch(tr[s].x, FS, tr[s].rpm, SKF_6205) for s in SIZES}
    Dte = {s: daes_batch(te[s].x, FS, te[s].rpm, SKF_6205) for s in SIZES}
    for shared in (True, False):
        for seed in seeds:
            for a in SIZES:
                m = HarmonicNetClassifier(shared=shared, seed=seed).fit(Dtr[a], tr[a].y)
                for b in SIZES:
                    if a == b:
                        continue
                    p, y = m.predict(Dte[b]), te[b].y
                    log({"part": "A", "model": "SHD_shared" if shared else "SHD_unshared", "seed": seed,
                         "pair": f"{a}->{b}", "acc": float(np.mean(p == y)),
                         "recall": [float(np.mean(p[y == c] == c)) for c in range(4)]})


def part_b(root, log):
    for L in INTERVALS:
        cal = []
        for load in (1, 2, 3):
            x, rpm = _signal(root, "Normal", load)
            x = x[:int(0.6 * len(x))]
            step = max(L // 4, 512)
            cal += [comb(daes(x[s:s + L], FS, rpm, SKF_6205)) for s in range(0, len(x) - L + 1, step)]
        cal = np.array(cal)
        mu, sd = cal.mean(0), cal.std(0) + 1e-6
        thr = float(np.percentile(((cal - mu) / sd).max(1), 99))
        hits = {c: [] for c in range(4)}
        for size in SIZES:
            for ci, cls in enumerate(CLASSES_4):
                for load in (1, 2, 3):
                    x, rpm = _signal(root, rec_name(cls, size), load)
                    if cls == "Normal":
                        x = x[int(0.6 * len(x)):]
                    for s in range(0, len(x) - L + 1, L):
                        z = (comb(daes(x[s:s + L], FS, rpm, SKF_6205)) - mu) / sd
                        hits[ci].append(int(1 + z.argmax()) if z.max() > thr else 0)
                        hits[ci][-1] = hits[ci][-1] == ci
        log({"part": "B", "model": "DAES_comb_calibrated", "interval_samples": L, "interval_s": L / FS,
             "threshold_z": thr, "n_per_class": [len(hits[c]) for c in range(4)],
             "recall": [float(np.mean(hits[c])) for c in range(4)]})


def part_c(root, e4_npz, log):
    z = np.load(e4_npz)
    starts = {}
    for size in SIZES:
        for load in (1, 2, 3):
            for ci, cls in enumerate(CLASSES_4):
                x, _ = _signal(root, rec_name(cls, size), load)
                if cls == "Normal":
                    x = x[int(0.6 * len(x)):]
                starts[(size, load, ci)] = np.linspace(0, len(x) - L_WIN, 220).astype(int)
    for L in INTERVALS:
        for model in ("WDCNN", "physics_rule", "hybrid"):
            recs = []
            for seed in (0, 1, 2):
                for a in SIZES:
                    for b in SIZES:
                        if a == b:
                            continue
                        p = z[f"{model}_{seed}_{a}_{b}"]
                        hits, k = {c: [] for c in range(4)}, 0
                        for load in (1, 2, 3):
                            for ci in range(4):
                                pp, st = p[k:k + 220], starts[(b, load, ci)]
                                k += 220
                                if L == L_WIN:
                                    hits[ci] += list(pp == ci)
                                    continue
                                seg = st // L
                                ok = st + L_WIN <= (seg + 1) * L
                                for s in np.unique(seg[ok]):
                                    vote = np.bincount(pp[ok & (seg == s)], minlength=4).argmax()
                                    hits[ci].append(vote == ci)
                        recs.append([float(np.mean(hits[c])) for c in range(4)])
            log({"part": "C", "model": model, "interval_samples": L, "interval_s": L / FS,
                 "recall": np.mean(recs, 0).tolist(), "recall_sd": np.std(recs, 0).tolist()})


def figure(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    series = [("C", "WDCNN", "WDCNN (vote over interval)", "#257de0", "o"),
              ("C", "hybrid", "Hybrid (vote over interval)", "#00b894", "s"),
              ("B", "DAES_comb_calibrated", "DAES physics, integrated over interval", "#f47230", "D")]
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
    for ax, (k, title) in zip(axes, [(4, "4 classes (healthy, inner, outer, ball)"),
                                     (3, "3 classes (healthy, inner, outer)")]):
        for part, model, label, col, mk in series:
            rs = sorted([r for r in rows if r["part"] == part and r["model"] == model], key=lambda r: r["interval_s"])
            ax.plot([r["interval_s"] for r in rs], [100 * np.mean(r["recall"][:k]) for r in rs],
                    color=col, lw=2, marker=mk, ms=5, markeredgecolor="white", label=label)
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.set_xlabel("Decision interval (s)")
        ax.set_xticks([L / FS for L in INTERVALS], [f"{L / FS:.2f}" for L in INTERVALS])
        ax.set_ylim(40, 100)
    axes[0].set_ylabel("Balanced accuracy (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.6, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Development set (CWRU fault-size splits): voting does not fix the CNN's errors, "
                 "longer physics integration helps", x=0.01, ha="left", fontsize=9, color=INK, y=1.01)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "fig8_decision_interval.png", dpi=220, bbox_inches="tight")
    fig.savefig(out / "fig8_decision_interval.pdf", bbox_inches="tight")
    plt.close(fig)


def summary(rows, out):
    lines = ["# E6 - Phase 3a development results (CWRU fault-size splits only)", "",
             "| Model | Accuracy (4 cl.) | Healthy | Inner | Outer | Ball |", "|---|---|---|---|---|---|"]
    for m in ("SHD_shared", "SHD_unshared"):
        rs = [r for r in rows if r["part"] == "A" and r["model"] == m]
        if rs:
            rc = np.mean([r["recall"] for r in rs], 0) * 100
            acc = [100 * r["acc"] for r in rs]
            lines.append(f"| {m} (discriminative, 0.17 s) | {np.mean(acc):.1f} ± {np.std(acc):.1f} % | "
                         + " | ".join(f"{v:.0f} %" for v in rc) + " |")
    lines += ["", "| Decision interval | Model | Balanced 4 cl. | Balanced 3 cl. (N/IR/OR) | Healthy | Inner | Outer | Ball |",
              "|---|---|---|---|---|---|---|---|"]
    for L in INTERVALS:
        for part, model in (("C", "WDCNN"), ("C", "physics_rule"), ("C", "hybrid"), ("B", "DAES_comb_calibrated")):
            r = next((r for r in rows if r["part"] == part and r["model"] == model and r["interval_samples"] == L), None)
            if r:
                rc = 100 * np.array(r["recall"])
                lines.append(f"| {L / FS:.2f} s | {model} | {rc.mean():.1f} % | {rc[:3].mean():.1f} % | "
                             + " | ".join(f"{v:.0f} %" for v in rc) + " |")
    (out / "e6_dev_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cwru")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--parts", nargs="+", default=["A", "B", "C"])
    ap.add_argument("--e4", default="results/repro/e4_predictions.npz")
    ap.add_argument("--out", default="results/phase3")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "e6_dev.jsonl"
    rows = [json.loads(l) for l in open(path)] if path.exists() else []
    rows = [r for r in rows if r["part"] not in a.parts]

    def log(r):
        rows.append(r)
        print(json.dumps(r), flush=True)

    if "B" in a.parts:
        part_b(a.data, log)
    if "C" in a.parts:
        part_c(a.data, a.e4, log)
    if "A" in a.parts:
        part_a(a.data, a.seeds, log)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    figure(rows, out)
    summary(rows, out)


if __name__ == "__main__":
    main()
