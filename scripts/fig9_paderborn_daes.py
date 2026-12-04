"""fig9 (Paderborn dev split only): mean DAES of a healthy, an artificial outer-race and an
artificial inner-race bearing at 1500 and 900 rpm.

Bearings fixed in advance as the first of each dev list (configs/paderborn_split.json): K001
(healthy), KA01 (outer race), KI01 (inner race). Conditions N15_M07_F10 (1500 rpm) and
N09_M07_F10 (900 rpm). Every measurement of that bearing and condition is cut into
non-overlapping 1-s windows (64 000 samples at the native 64 kHz). The DAES of each window is
computed with PADERBORN_6203 and the window's mean measured shaft speed, then averaged.

Expected: a comb of peaks at u = 1, 2, 3 in the BPFO channel for KA01 and in the BPFI channel for
KI01, none for K001. Nothing is tuned. The comb evidence (pdm.daes_rule.comb) of every panel is
written to results/phase3/fig9_daes_dev.json, so the claim can be checked in numbers.

Usage:  python scripts/fig9_paderborn_daes.py [--data data/paderborn] [--out results/phase3]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from pdm.bearing import PADERBORN_6203
from pdm.daes_rule import comb
from pdm.datasets import paderborn as P
from pdm.dsp.daes import DEFECTS, daes, grid

BEARINGS = [("K001", "healthy"), ("KA01", "outer race (artificial)"), ("KI01", "inner race (artificial)")]
CONDITIONS = [("N15_M07_F10", 1500), ("N09_M07_F10", 900)]
WIN_S = 1.0


def mean_daes(data, bearing, cond):
    ms = P.load("dev", root=data, conditions=[cond], bearings_only=[bearing])
    D, rpm = [], []
    for m in ms:
        L = int(WIN_S * m.fs)
        for s in range(0, len(m.x) - L + 1, L):
            D.append(daes(m.x[s:s + L], m.fs, m.rpm, PADERBORN_6203))
        rpm.append(m.rpm)
    return np.mean(D, 0), len(D), len(ms), float(np.mean(rpm))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/paderborn")
    ap.add_argument("--out", default="results/phase3")
    a = ap.parse_args()
    out = Path(a.out)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    COL = {"BPFI": "#257de0", "BPFO": "#f47230", "2BSF": "#00b894"}
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    edges = grid()
    u = 0.5 * (edges[:-1] + edges[1:])
    fig, axes = plt.subplots(len(CONDITIONS), len(BEARINGS), figsize=(7.4, 4.2), sharex=True, sharey=True)
    record = []
    for i, (cond, nominal) in enumerate(CONDITIONS):
        for j, (b, label) in enumerate(BEARINGS):
            D, n_win, n_meas, rpm = mean_daes(a.data, b, cond)
            ev = comb(D)
            record.append({"bearing": b, "class": label, "condition": cond, "nominal_rpm": nominal,
                           "mean_measured_rpm": rpm, "n_measurements": n_meas, "n_windows_1s": n_win,
                           "comb_evidence": {d: float(v) for d, v in zip(DEFECTS, ev)},
                           "strongest_channel": DEFECTS[int(np.argmax(ev))]})
            ax = axes[i, j]
            for c, d in enumerate(DEFECTS):
                ax.plot(u, D[c], color=COL[d], lw=1.1, label=f"{d} channel")
            for h in (1, 2, 3):
                ax.axvline(h, color=INK2, lw=0.6, ls=":")
            ax.set_title(f"{b}, {label}\n{cond}, {rpm:.0f} rpm, {n_win} windows", loc="left",
                         fontsize=7.5, color=INK)
            if i == len(CONDITIONS) - 1:
                ax.set_xlabel("u = f / f_defect")
        axes[i, 0].set_ylabel("mean DAES (log level)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Paderborn dev split: mean defect-aligned envelope spectrum, 1-s windows (native 64 kHz)",
                 x=0.01, ha="left", fontsize=9, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "fig9_paderborn_daes.png", dpi=220, bbox_inches="tight")
    fig.savefig(out / "fig9_paderborn_daes.pdf", bbox_inches="tight")
    (out / "fig9_daes_dev.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    for r in record:
        print(r["bearing"], r["condition"], f"{r['mean_measured_rpm']:.0f} rpm", "comb evidence",
              {k: round(v, 2) for k, v in r["comb_evidence"].items()}, "->", r["strongest_channel"])


if __name__ == "__main__":
    main()
