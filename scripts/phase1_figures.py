"""Figures for Phase 1 (thesis-ready PNG + PDF). Run after phase1_verify.py.

Usage:  python scripts/phase1_figures.py --data data/cwru
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

from pdm.bearing import SKF_6205
from pdm.datasets.cwru import load_record
from pdm.dsp.envelope import ses_cpw

# Palette: categorical slots 1-3 (validated all-pairs, light mode); text inks; status
COL = {"OR": "#257de0", "IR": "#f47230", "B": "#00b894", "Normal": "#666666"}
TARGET = {"OR": "BPFO", "IR": "BPFI", "B": "2BSF"}
NAME = {"OR": "Outer race", "IR": "Inner race", "B": "Ball", "Normal": "Healthy"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
GOOD, CRIT, MISS = "#0aac23", "#dc3c3d", "#d9d9d9"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "savefig.dpi": 220, "savefig.bbox": "tight",
})


def save(fig, out, name):
    fig.savefig(out / f"{name}.png")
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def fig_envelope_spectra(data, out, df):
    cases = [("Normal", "Normal/Normal_1.mat"), ("IR", "12k_DE/IR007_1.mat"),
             ("OR", "12k_DE/OR007@6_1.mat"), ("B", "12k_DE/B028_1.mat")]
    fig, axes = plt.subplots(4, 1, figsize=(6.6, 7.6), sharex=True)
    for ax, (fault, rel) in zip(axes, cases):
        rec = load_record(Path(data, rel), target_fs=12_000)
        f, s = ses_cpw(rec.signal, rec.fs)
        ff = SKF_6205.fault_frequencies(rec.rpm)
        m = f <= 600
        s_n = s[m] / np.median(s[m])
        ax.plot(f[m], s_n, color=COL[fault], lw=1.0)
        row = df[df.record == rec.label].iloc[0]
        if fault == "Normal":
            for k, y in (("OR", 0.92), ("B", 0.78), ("IR", 0.64)):
                ax.axvline(ff[TARGET[k]], color=COL[k], ls="--", lw=0.9)
                ax.text(ff[TARGET[k]] + 4, y, TARGET[k], transform=ax.get_xaxis_transform(),
                        color=INK2, fontsize=7.5)
            title = f"{rec.label}  ({NAME[fault]}, {rec.rpm:.0f} rpm): no defect line stands out"
        else:
            f0 = ff[TARGET[fault]]
            for h in (1, 2, 3):
                ax.axvline(h * f0, color=INK2, ls="--", lw=0.8)
                ax.text(h * f0 + 4, 0.92, f"{h}x{TARGET[fault]}", transform=ax.get_xaxis_transform(),
                        color=INK2, fontsize=7.5)
            score = row[f"score_cpw_{fault}"]
            title = (f"{rec.label}  ({NAME[fault]}, {rec.rpm:.0f} rpm): "
                     f"{TARGET[fault]} theory {f0:.1f} Hz, measured {row[f'fmeas_cpw_{fault}']:.1f} Hz, "
                     f"score {score:.1f} dB")
        ax.set_title(title, loc="left", fontsize=8.5, color=INK)
        ax.set_ylabel("SES / median")
        ax.set_ylim(bottom=0)
    axes[-1].set_xlabel("Envelope frequency (Hz)")
    axes[-1].set_xlim(0, 600)
    fig.suptitle("Squared envelope spectra (cepstral pre-whitening) with theoretical defect frequencies",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, out, "fig1_envelope_spectra")


def fig_diagnosis_matrix(out, df):
    faults = df[df.fault != "Normal"].copy()
    faults["group"] = faults.record.str.rsplit("_", n=1).str[0]
    order = sorted(faults.group.unique(), key=lambda g: ({"IR": 0, "OR": 1, "B": 2}[faults[faults.group == g].fault.iloc[0]], g))
    groups = ["Normal"] + order
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 6.4), sharey=True)
    for ax, (m, title) in zip(axes, [("sk", "Spectral-kurtosis band-pass"), ("cpw", "Cepstral pre-whitening")]):
        for yi, g in enumerate(groups):
            sub = df[df.fault == "Normal"] if g == "Normal" else faults[faults.group == g]
            for _, r in sub.iterrows():
                pred, true = r[f"pred_{m}"], r.fault
                if pred == true:
                    c, t, tc = GOOD, "OK", "white"
                elif pred == "Normal":
                    c, t, tc = MISS, "missed", INK
                else:
                    c, t, tc = CRIT, f"as {pred}", "white"
                ax.add_patch(plt.Rectangle((r.load_hp + 0.04, yi + 0.06), 0.92, 0.88, color=c, lw=0))
                ax.text(r.load_hp + 0.5, yi + 0.5, t, ha="center", va="center", fontsize=6.8, color=tc)
        ax.set_xlim(0, 4)
        ax.set_ylim(len(groups), 0)
        ax.set_xticks(np.arange(4) + 0.5, [f"{i} hp" for i in range(4)])
        ax.set_yticks(np.arange(len(groups)) + 0.5, groups)
        ax.tick_params(length=0)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        acc = 100 * (df[f"pred_{m}"] == df.fault).mean()
        ax.set_title(f"{title}\n{acc:.0f} % of 64 records correct", fontsize=9, color=INK)
        ax.set_xlabel("Motor load")
    fig.suptitle("Rule-based diagnosis of every CWRU 12 kHz drive-end record",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.text(0.01, 0.005, "OK = correct defect type   missed = declared healthy   as X = wrong defect type",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    save(fig, out, "fig2_diagnosis_matrix")


def fig_frequency_deviation(out, df):
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    rng = np.random.default_rng(0)
    for yi, k in enumerate(["OR", "IR", "B"]):
        g = df[(df.fault == k) & (df.pred_cpw == k)]
        e = 100 * (g[f"fmeas_cpw_{k}"] - g[f"ftheo_{k}"]) / g[f"ftheo_{k}"]
        ax.scatter(e, yi + rng.uniform(-0.12, 0.12, len(e)), s=30, color=COL[k],
                   edgecolor="white", linewidth=1.0, zorder=3)
        ax.text(2.05, yi, f"n={len(e)}, median {np.median(e):+.2f} %", va="center", fontsize=8, color=INK2)
    ax.axvline(0, color=INK2, lw=0.8)
    for xv in (-2, 2):
        ax.axvline(xv, color=INK2, ls=":", lw=0.8)
    ax.set_yticks([0, 1, 2], [f"{NAME[k]} ({TARGET[k]})" for k in ["OR", "IR", "B"]])
    ax.set_xlim(-2, 3.4)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_ylim(2.5, -0.5)
    ax.set_xlabel("Measured minus theoretical defect frequency (% of theory); dotted = search window")
    det = df[(df.fault != "Normal") & (df.pred_cpw == df.fault)]
    err = np.array([100 * abs(r[f"fmeas_cpw_{r.fault}"] - r[f"ftheo_{r.fault}"]) / r[f"ftheo_{r.fault}"]
                    for _, r in det.iterrows()])
    ax.set_title(f"{(err <= 0.7).sum()} of {len(err)} detected faults sit within 0.7 % of the theoretical frequency",
                 loc="left", fontsize=9.5, color=INK)
    fig.tight_layout()
    save(fig, out, "fig3_frequency_deviation")


def fig_kurtosis(out, df):
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    rng = np.random.default_rng(1)
    for yi, k in enumerate(["Normal", "IR", "OR", "B"]):
        g = df[df.fault == k]
        ax.scatter(g["kurtosis"], yi + rng.uniform(-0.13, 0.13, len(g)), s=28, color=COL[k],
                   edgecolor="white", linewidth=1.0, zorder=3)
    ax.axvline(3, color=INK2, ls="--", lw=0.8)
    ax.text(3.15, -0.42, "Gaussian = 3", fontsize=7.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xticks([2, 3, 5, 10, 20, 40], ["2", "3", "5", "10", "20", "40"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(range(4), [NAME[k] for k in ["Normal", "IR", "OR", "B"]])
    ax.set_ylim(3.5, -0.5)
    ax.set_xlabel("Kurtosis of the raw drive-end signal (log scale)")
    ax.set_title("Kurtosis flags impulsive faults but cannot say which part is damaged",
                 loc="left", fontsize=9.5, color=INK)
    fig.tight_layout()
    save(fig, out, "fig4_kurtosis")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cwru")
    ap.add_argument("--out", default="results/phase1")
    a = ap.parse_args()
    out = Path(a.out)
    df = pd.read_csv(out / "records.csv")
    fig_envelope_spectra(a.data, out, df)
    fig_diagnosis_matrix(out, df)
    fig_frequency_deviation(out, df)
    fig_kurtosis(out, df)


if __name__ == "__main__":
    main()
