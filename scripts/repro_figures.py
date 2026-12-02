"""Figures + summary table for the base-paper reproduction (E1-E3) and leakage-free study (E4)."""
from __future__ import annotations

import argparse
import sys
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Values reported by Zhang et al. (2017), Sensors 17(2):425
PAPER = {
    "E1": 100.0,
    "E2": 90.0, "E2_adabn": 95.9,
    "E3": {-4: 51.75, -2: 67.15, 0: 82.03, 2: 93.06, 4: 98.07, 6: 99.29, 8: 99.79, 10: 99.81},  # WDCNN(64)
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C_PAPER, C_OURS = "#9c9c9c", "#257de0"
C_MODEL = {"WDCNN": "#257de0", "physics_rule": "#f47230", "hybrid": "#00b894"}
NAME = {"WDCNN": "WDCNN (base paper)", "physics_rule": "Physics rule (no training)",
        "hybrid": "Physics-guided hybrid (preliminary)"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "savefig.dpi": 220, "savefig.bbox": "tight",
})


def load(path):
    return [json.loads(l) for l in open(path)]


def bar_labels(ax, bars, fmt="{:.1f}", errs=None):
    """Value above each bar, lifted above its error bar so the two never collide."""
    errs = [0] * len(bars) if errs is None else list(np.atleast_1d(errs))
    for b, e in zip(bars, errs):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + (e or 0) + 1.2, fmt.format(b.get_height()),
                ha="center", va="bottom", fontsize=7.5, color=INK)


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # tables contain ± and arrows; Windows consoles default to cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/repro")
    a = ap.parse_args()
    d = Path(a.dir)
    R = load(d / "results.jsonl")
    E4 = load(d / "e4.jsonl")

    e1 = [100 * r["acc"] for r in R if r["exp"] == "E1"]
    e2 = defaultdict(list)
    for r in R:
        if r["exp"] == "E2":
            e2["plain"].append(100 * r["acc"]); e2["adabn"].append(100 * r["acc_adabn"])
            e2[r["pair"]].append((100 * r["acc"], 100 * r["acc_adabn"]))
    e3 = defaultdict(list)
    for r in R:
        if r["exp"] == "E3":
            e3[r["snr_db"]].append(100 * r["acc"])

    # ---------- Figure 5: reproduction of the base paper ----------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1.05, 1]})
    cats = ["Same loads\n(D to D)", "Cross-load\n(6 pairs)", "Cross-load\n+ AdaBN"]
    paper = [PAPER["E1"], PAPER["E2"], PAPER["E2_adabn"]]
    ours = [np.mean(e1), np.mean(e2["plain"]), np.mean(e2["adabn"])]
    err = [np.std(e1), np.std(e2["plain"]), np.std(e2["adabn"])]
    x = np.arange(3); w = 0.36
    b1 = ax1.bar(x - w / 2 - 0.01, paper, w, color=C_PAPER, label="Reported in paper")
    b2 = ax1.bar(x + w / 2 + 0.01, ours, w, color=C_OURS, label="Our reproduction", yerr=err,
                 error_kw={"ecolor": INK2, "elinewidth": 0.8, "capsize": 2})
    bar_labels(ax1, b1); bar_labels(ax1, b2, errs=err)
    ax1.set_xticks(x, cats); ax1.set_ylim(0, 112); ax1.set_ylabel("Test accuracy (%)")
    ax1.set_title("WDCNN results reproduced", loc="left", fontsize=9.5, color=INK)

    snrs = sorted(e3)
    ax2.plot(snrs, [PAPER["E3"][s] for s in snrs], color=C_PAPER, lw=2, marker="o", ms=5,
             markeredgecolor="white", label="Reported in paper (kernel 64)")
    ax2.plot(snrs, [np.mean(e3[s]) for s in snrs], color=C_OURS, lw=2, marker="o", ms=5,
             markeredgecolor="white", label="Our reproduction")
    ax2.set_xlabel("Test SNR (dB), trained on clean signals"); ax2.set_ylabel("Test accuracy (%)")
    ax2.set_ylim(0, 105); ax2.set_xticks(snrs)
    ax2.set_title("Robustness to additive noise", loc="left", fontsize=9.5, color=INK)
    ax2.grid(True, axis="both")
    fig.legend([b1, b2], ["Reported by Zhang et al. (2017), first kernel 64", "Our reproduction (3 seeds)"],
               loc="lower center", ncol=2, frameon=False, fontsize=7.8, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(d / "fig5_wdcnn_reproduction.png"); fig.savefig(d / "fig5_wdcnn_reproduction.pdf")
    plt.close(fig)

    # ---------- Figure 6: leakage-free evaluation ----------
    acc4 = defaultdict(list); rec4 = defaultdict(list)
    for r in E4:
        acc4[r["model"]].append(100 * r["acc"]); rec4[r["model"]].append(np.array(r["recall"]) * 100)
    models = ["WDCNN", "physics_rule", "hybrid"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [0.9, 1.3]})
    labels = ["WDCNN\npaper\nsplit", "WDCNN\nfault-size\nsplit", "Physics\nfault-size\nsplit",
              "Hybrid\nfault-size\nsplit"]
    vals = [np.mean(e1), np.mean(acc4["WDCNN"]), np.mean(acc4["physics_rule"]), np.mean(acc4["hybrid"])]
    errs = [np.std(e1), np.std(acc4["WDCNN"]), np.std(acc4["physics_rule"]), np.std(acc4["hybrid"])]
    cols = [C_PAPER, C_MODEL["WDCNN"], C_MODEL["physics_rule"], C_MODEL["hybrid"]]
    b = ax1.bar(np.arange(4), vals, 0.62, color=cols, yerr=errs,
                error_kw={"ecolor": INK2, "elinewidth": 0.8, "capsize": 2})
    bar_labels(ax1, b, errs=errs)
    ax1.axhline(25, color=INK2, ls=":", lw=0.8)
    ax1.text(3.95, 26.5, "chance", fontsize=7, color=INK2, ha="right")
    ax1.set_xticks(np.arange(4), labels, fontsize=7.4); ax1.set_ylim(0, 112); ax1.set_xlim(-0.5, 4.0)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Same network, honest split", loc="left", fontsize=9.5, color=INK)

    cls = ["Healthy", "Inner race", "Outer race", "Ball"]
    xw = np.arange(4); w = 0.26
    for i, m in enumerate(models):
        mean = np.mean(rec4[m], 0)
        bb = ax2.bar(xw + (i - 1) * (w + 0.02), mean, w, color=C_MODEL[m], label=NAME[m])
    ax2.set_xticks(xw, cls); ax2.set_ylim(0, 112); ax2.set_ylabel("Recall per class (%)")
    ax2.set_title("Complementary strengths", loc="left", fontsize=9.5, color=INK)
    h, l = ax2.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.6, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Leakage-free evaluation: train on one fault size, test on the other two (different bearings)",
                 x=0.01, ha="left", fontsize=9.5, color=INK, y=1.02)
    fig.text(0.01, -0.06, "Error bars: spread over the 6 train-to-test size pairs x 3 seeds. "
             "The hybrid rule was chosen after seeing these splits; see Figure 7 for unseen bearings.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(d / "fig6_leakage_free.png"); fig.savefig(d / "fig6_leakage_free.pdf")
    plt.close(fig)

    # ---------- Figure 7: unseen bearings (fan end) ----------
    e5_path = d / "e5.jsonl"
    E5 = load(e5_path) if e5_path.exists() else []
    if E5:
        order = [("physics_rule", "Physics rule", C_MODEL["physics_rule"], None),
                 ("WDCNN", "WDCNN", C_MODEL["WDCNN"], None),
                 ("WDCNN+AdaBN", "WDCNN\n+ AdaBN", C_MODEL["WDCNN"], "////"),
                 ("hybrid", "Hybrid", C_MODEL["hybrid"], None),
                 ("hybrid+AdaBN", "Hybrid\n+ AdaBN", C_MODEL["hybrid"], "////")]
        fig, ax = plt.subplots(figsize=(5.6, 2.9))
        for i, (k, lab, col, hatch) in enumerate(order):
            v = [100 * r["balanced_acc"] for r in E5 if r["model"] == k]
            b = ax.bar(i, np.mean(v), 0.62, color=col, hatch=hatch, edgecolor="white", linewidth=0,
                       yerr=np.std(v) if len(v) > 1 else None,
                       error_kw={"ecolor": INK2, "elinewidth": 0.8, "capsize": 2})
            bar_labels(ax, b, errs=[np.std(v) if len(v) > 1 else 0])
        ax.axhline(25, color=INK2, ls=":", lw=0.8)
        ax.text(4.95, 26.5, "chance", fontsize=7, color=INK2, ha="right")
        ax.set_xticks(range(5), [o[1] for o in order], fontsize=8); ax.set_xlim(-0.5, 5.0)
        ax.set_ylim(0, 100); ax.set_ylabel("Balanced accuracy (%)")
        ax.set_title("Unseen bearings: trained on drive end, tested on fan-end bearings (SKF 6203)",
                     loc="left", fontsize=9, color=INK)
        fig.tight_layout()
        fig.savefig(d / "fig7_unseen_bearings.png"); fig.savefig(d / "fig7_unseen_bearings.pdf")
        plt.close(fig)

    # ---------- summary table ----------
    lines = ["| Experiment | Paper (Zhang et al. 2017) | Ours (mean ± sd, 3 seeds) |", "|---|---|---|",
             f"| E1 same domain (D→D) | {PAPER['E1']:.1f} % | {np.mean(e1):.1f} ± {np.std(e1):.1f} % |",
             f"| E2 cross-load, WDCNN | {PAPER['E2']:.1f} % | {np.mean(e2['plain']):.1f} ± {np.std(e2['plain']):.1f} % |",
             f"| E2 cross-load, WDCNN + AdaBN | {PAPER['E2_adabn']:.1f} % | {np.mean(e2['adabn']):.1f} ± {np.std(e2['adabn']):.1f} % |"]
    for s in snrs:
        lines.append(f"| E3 noise, SNR {s:+d} dB | {PAPER['E3'][s]:.2f} % | {np.mean(e3[s]):.1f} ± {np.std(e3[s]):.1f} % |")
    lines += ["", "| E4 leakage-free (4 classes) | Accuracy | Healthy | Inner | Outer | Ball |", "|---|---|---|---|---|---|"]
    for m in models:
        rc = np.mean(rec4[m], 0)
        lines.append(f"| {NAME[m]} | {np.mean(acc4[m]):.1f} ± {np.std(acc4[m]):.1f} % | "
                     + " | ".join(f"{v:.0f} %" for v in rc) + " |")
    pairs = sorted(k for k in e2 if "->" in k)
    lines += ["", "| E2 pair | WDCNN | + AdaBN |", "|---|---|---|"]
    for p in pairs:
        v = np.array(e2[p])
        lines.append(f"| {p} | {v[:, 0].mean():.1f} % | {v[:, 1].mean():.1f} % |")
    if E5:
        lines += ["", "| E5 unseen fan-end bearings | Balanced accuracy | Healthy | Inner | Outer | Ball |",
                  "|---|---|---|---|---|---|"]
        for k in ["physics_rule", "physics_rule_wrong_geometry", "WDCNN", "WDCNN+AdaBN", "hybrid", "hybrid+AdaBN"]:
            rs = [r for r in E5 if r["model"] == k]
            ba = [100 * r["balanced_acc"] for r in rs]
            rc = np.mean([r["recall"] for r in rs], 0) * 100
            lines.append(f"| {k} | {np.mean(ba):.1f} ± {np.std(ba):.1f} % | " + " | ".join(f"{v:.0f} %" for v in rc) + " |")
    (d / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")  # "→", "±" fail in cp1252
    print("\n".join(lines))


if __name__ == "__main__":
    main()
