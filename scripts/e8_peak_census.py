"""E8 / A2 (Paderborn dev split only): census of the recurring envelope-spectrum peaks of the
healthy bearings, and the electrical quantities of the rig.

Data: K001-K003 (the dev healthy bearings), all 4 operating conditions, every measurement as a
whole record (about 4.01 s, 256 823 samples at 64 kHz). Nothing is tuned here; the outputs are
descriptive.

Per record:
  * shaft speed: mean and SD of the speed channel (rev/min, 4 kHz);
  * electrical frequency f_e: frequency of the largest line of the phase-current spectrum between
    5 and 500 Hz (Hann window, parabolic interpolation of the peak), and f_e / f_r, which for a
    synchronous motor is the number of pole pairs;
  * inverter switching frequency: frequency of the largest line of the Welch PSD between 2 kHz and
    31 kHz, separately for the phase current and the vibration.

Envelope spectrum on a Hz axis with the DAES pre-processing (pdm.dsp.daes._ses: cepstral
pre-whitening, squared envelope, Hann, FFT of 2^18 points; bin 0.244 Hz, resolution
Delta f = 1/T = 0.249 Hz). Prominence of each bin = 20 log10( S / local median ), the local median
taken over +/-10 Hz. A peak is a local maximum (at least 3 bins from the next) of at least 10 dB,
between 0.5 and 25 shaft orders. 10 dB: for a noise-only bin the amplitude is Rayleigh-distributed,
and the probability that it exceeds 3.16 times the median is exp(-(3.16*1.177)^2/2) ~ 1e-3.

Recurring peaks: within one condition, the peaks of all records are grouped in Hz (single linkage,
gap <= 2 bins). A group is kept if it appears in >= 50 % of the condition's records. Each kept
group is classified (labels may overlap, all are reported):
  * "order k"   its frequency is within Delta f of k * f_r (condition mean speed);
  * "fixed Hz"  a group of the other speed (1500 vs 900 rpm) lies within Delta f in Hz;
  * "m fe"      within Delta f of m * f_e (condition mean f_e);
  * "other"     none of the above.
Its mean prominence (dB, over the records that have it) and the DAES comb window it falls in
(channel, h; pdm.diagnosability.comb_windows) are reported.

Outputs: results/phase3/e8_peak_census.jsonl (one line per record, then one per peak group),
e8_peak_census.md, fig11_comb_windows_census.png/.pdf.

Usage:  python scripts/e8_peak_census.py [--data data/paderborn] [--out results/phase3]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, welch

from pdm.bearing import PADERBORN_6203, SKF_6203, SKF_6205
from pdm.datasets import paderborn as P
from pdm.diagnosability import comb_windows
from pdm.dsp.daes import _ses

HEALTHY = ["K001", "K002", "K003"]
NFFT = 2 ** 18
MED_HZ = 10.0
MIN_DB = 10.0
RECUR = 0.5


def _peak_freq(f, A, lo, hi):
    """Frequency of the largest value of A in [lo, hi], refined by a parabola through 3 bins."""
    i0 = np.searchsorted(f, lo); i = i0 + int(np.argmax(A[i0:np.searchsorted(f, hi)]))
    a, b, c = np.log(A[i - 1:i + 2] + 1e-30)
    return float(f[i] + 0.5 * (a - c) / (a - 2 * b + c) * (f[1] - f[0]))


def record_stats(args):
    """Speed, f_e, switching frequencies and SES peaks of one healthy record."""
    b, cond, idx, x, fs, side = args
    speed, sfs = side["speed"]
    cur, cfs = side["current"]
    rpm = float(speed.mean()); fr = rpm / 60
    T = len(x) / fs
    # electrical frequency from the phase current
    fc = np.fft.rfftfreq(len(cur), 1 / cfs)
    C = np.abs(np.fft.rfft((cur - cur.mean()) * np.hanning(len(cur))))
    fe = _peak_freq(fc, C, 5.0, 500.0)
    # switching frequency (Welch PSD, 8192-point segments, 7.8 Hz resolution)
    fw, Pc = welch(cur, cfs, nperseg=8192)
    fv, Pv = welch(x, fs, nperseg=8192)
    sw_cur = _peak_freq(fw, Pc, 2000, 31000)
    sw_vib = _peak_freq(fv, Pv, 2000, 31000)
    # is the current's switching line visible in the vibration? PSD max within +/-30 Hz of it,
    # over the PSD median within +/-1 kHz (dB)
    near = np.abs(fv - sw_cur)
    sw_vib_db = float(10 * np.log10(Pv[near <= 30].max() / np.median(Pv[near <= 1000])))
    # SES on a Hz axis, prominence over the local median
    f, S = _ses(x.astype(np.float64), fs, NFFT)
    top = np.searchsorted(f, 27 * fr)
    df = f[1] - f[0]
    med = median_filter(S[:top], size=2 * int(MED_HZ / df) + 1, mode="nearest")
    prom = 20 * np.log10(S[:top] / (med + 1e-30) + 1e-30)
    pk, _ = find_peaks(prom, height=MIN_DB, distance=3)
    pk = pk[(f[pk] >= 0.5 * fr) & (f[pk] <= 25 * fr)]
    return {"bearing": b, "condition": cond, "index": idx, "T_s": T, "rpm_mean": rpm,
            "rpm_sd": float(speed.std()), "fe_hz": fe, "fe_over_fr": fe / fr,
            "switch_current_hz": sw_cur, "switch_vibration_hz": sw_vib,
            "vib_db_at_switch": sw_vib_db,
            "peaks_hz": f[pk].tolist(), "peaks_db": prom[pk].tolist(),
            "ses_order_axis": (f[:top] / fr).astype(np.float32), "ses_db": prom.astype(np.float32)}


def group_peaks(recs, tol_hz):
    """Single-linkage groups of the peaks of all records of one condition (gap <= tol_hz)."""
    pts = sorted((f, db, r) for r, rec in enumerate(recs) for f, db in zip(rec["peaks_hz"], rec["peaks_db"]))
    groups, cur = [], []
    for p in pts:
        if cur and p[0] - cur[-1][0] > tol_hz:
            groups.append(cur); cur = []
        cur.append(p)
    if cur:
        groups.append(cur)
    out = []
    for g in groups:
        recs_in = {r for _, _, r in g}
        if len(recs_in) >= RECUR * len(recs):
            # per record keep the strongest peak of the group
            best = {}
            for f, db, r in g:
                if r not in best or db > best[r][1]:
                    best[r] = (f, db)
            out.append({"hz": float(np.median([v[0] for v in best.values()])),
                        "presence": len(recs_in) / len(recs),
                        "mean_db": float(np.mean([v[1] for v in best.values()]))})
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/paderborn")
    ap.add_argument("--out", default="results/phase3")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out)
    conds = P.split_config()["conditions"]
    ms = P.load("dev", root=a.data, bearings_only=HEALTHY, side=("speed", "current"))
    with ProcessPoolExecutor(a.jobs) as ex:
        recs = list(ex.map(record_stats, [(m.bearing, m.condition, m.index, m.x, m.fs, m.side) for m in ms],
                           chunksize=4))
    T = float(np.median([r["T_s"] for r in recs])); dF = 1 / T
    cond_stats, groups = {}, {}
    for c in conds:
        rc = [r for r in recs if r["condition"] == c]
        cond_stats[c] = {k: float(np.mean([r[k] for r in rc])) for k in
                         ("rpm_mean", "rpm_sd", "fe_hz", "fe_over_fr", "switch_current_hz", "switch_vibration_hz",
                          "vib_db_at_switch")}
        cond_stats[c]["rpm_mean_sd_across_records"] = float(np.std([r["rpm_mean"] for r in rc]))
        cond_stats[c]["fe_over_fr_sd"] = float(np.std([r["fe_over_fr"] for r in rc]))
        cond_stats[c]["n_records"] = len(rc)
        groups[c] = group_peaks(rc, 2 * 64000 / NFFT)   # 2 bins
    windows = comb_windows(PADERBORN_6203)
    slow = [c for c in conds if c.startswith("N09")]
    fast = [c for c in conds if c.startswith("N15")]
    rows = []
    for c in conds:
        fr = cond_stats[c]["rpm_mean"] / 60; fe = cond_stats[c]["fe_hz"]
        other = [g["hz"] for oc in (fast if c in slow else slow) for g in groups[oc]]
        for g in groups[c]:
            f = g["hz"]; o = f / fr
            labels = []
            k = int(round(o))
            if k >= 1 and abs(f - k * fr) <= dF:
                labels.append(f"order {k}")
            if any(abs(f - h) <= dF for h in other):
                labels.append("fixed Hz")
            m = int(round(f / fe))
            if m >= 1 and abs(f - m * fe) <= dF:
                labels.append(f"{m} fe")
            win = [f"{d} h={w['h']}" for d, ws in windows.items() for w in ws if w["lo"] <= o < w["hi"]]
            rows.append({"kind": "peak_group", "condition": c, "hz": f, "order": o, "presence": g["presence"],
                         "mean_db": g["mean_db"], "labels": labels or ["other"], "comb_windows": win})
    with open(out / "e8_peak_census.jsonl", "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps({"kind": "record", **{k: v for k, v in r.items() if not k.startswith("ses_")}}) + "\n")
        for c in conds:
            fh.write(json.dumps({"kind": "condition", "condition": c, **cond_stats[c]}) + "\n")
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    write_md(out, conds, cond_stats, rows, dF, T)
    figure(out, recs, rows, conds)
    print((out / "e8_peak_census.md").read_text(encoding="utf-8"))


def _cls(labels):
    if any(l.startswith("order") for l in labels):
        return "shaft order"
    if "fixed Hz" in labels:
        return "fixed Hz"
    if any(l.endswith("fe") for l in labels):
        return "f_e multiple"
    return "other"


def write_md(out, conds, cs, rows, dF, T):
    L = ["# E8 / A2: healthy envelope-spectrum peak census (Paderborn dev, K001-K003)", "",
         "Generated by `scripts/e8_peak_census.py` from `e8_peak_census.jsonl`. Dev split only; nothing tuned.",
         f"Whole records (T = {T:.3f} s, Delta f = {dF:.3f} Hz). Peak: >= {MIN_DB:.0f} dB over the +/-{MED_HZ:.0f} Hz "
         f"local median; recurring: in >= {100 * RECUR:.0f} % of the condition's records.", "",
         "## Speed and electrical quantities (means over the condition's records)", "",
         "| Condition | records | speed mean (rpm) | speed SD within record (rpm) | SD of record means (rpm) "
         "| f_e (Hz) | f_e / f_r | SD of f_e/f_r | switching, current (Hz) | largest vibration line 2-31 kHz (Hz) "
         "| vibration at the switching frequency (dB over +/-1 kHz median) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in conds:
        s = cs[c]
        L.append(f"| {c} | {s['n_records']} | {s['rpm_mean']:.2f} | {s['rpm_sd']:.2f} | {s['rpm_mean_sd_across_records']:.2f} "
                 f"| {s['fe_hz']:.2f} | {s['fe_over_fr']:.3f} | {s['fe_over_fr_sd']:.4f} | {s['switch_current_hz']:.0f} "
                 f"| {s['switch_vibration_hz']:.0f} | {s['vib_db_at_switch']:.1f} |")
    L += ["", "## Recurring SES peaks", "",
          "Labels: `order k` = within Delta f of k f_r; `fixed Hz` = also present (within Delta f, in Hz) at the "
          "other speed; `m fe` = within Delta f of m f_e. Comb window: the DAES comb-rule window "
          "(`pdm.diagnosability.comb_windows`) that contains the peak.", ""]
    for c in conds:
        rc = [r for r in rows if r["condition"] == c]
        L += [f"### {c} ({len(rc)} recurring peaks)", "",
              "| Hz | order | presence | mean prominence (dB) | labels | class | comb window |", "|---|---|---|---|---|---|---|"]
        for r in sorted(rc, key=lambda r: r["hz"]):
            L.append(f"| {r['hz']:.2f} | {r['order']:.3f} | {100 * r['presence']:.0f} % | {r['mean_db']:.1f} "
                     f"| {', '.join(r['labels'])} | {_cls(r['labels'])} | {', '.join(r['comb_windows']) or '-'} |")
        L.append("")
    L += ["## Peaks inside comb windows, by class (count / mean prominence dB)", "",
          "| Condition | shaft order | fixed Hz | f_e multiple | other |", "|---|---|---|---|---|"]
    for c in conds:
        cells = []
        for k in ("shaft order", "fixed Hz", "f_e multiple", "other"):
            sel = [r for r in rows if r["condition"] == c and r["comb_windows"] and _cls(r["labels"]) == k]
            cells.append(f"{len(sel)} / {np.mean([r['mean_db'] for r in sel]):.1f}" if sel else "0")
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    L += ["", "Class priority when labels overlap: shaft order > fixed Hz > f_e multiple (all labels are in the "
          "table above)."]
    (out / "e8_peak_census.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def figure(out, recs, rows, conds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    COL = {"BPFI": "#257de0", "BPFO": "#f47230", "2BSF": "#00b894"}
    MARK = {"shaft order": ("o", "#191919"), "fixed Hz": ("s", "#c0392b"), "f_e multiple": ("^", "#8e44ad"),
            "other": ("x", "#7f8c8d")}
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
                         "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig = plt.figure(figsize=(7.4, 7.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.25, 1, 1], hspace=0.45)
    ax = fig.add_subplot(gs[0])
    bearings = [("CWRU DE SKF 6205", SKF_6205), ("CWRU FE SKF 6203", SKF_6203), ("Paderborn 6203", PADERBORN_6203)]
    y = 0; ticks = []
    for name, br in bearings:
        W = comb_windows(br)
        for d in ("BPFI", "BPFO", "2BSF"):
            for w in W[d]:
                ax.add_patch(plt.Rectangle((w["lo"], y - 0.35), w["hi"] - w["lo"], 0.7, color=COL[d], alpha=0.55, lw=0))
                ax.plot([w["h"] * br.fault_orders()[d]] * 2, [y - 0.35, y + 0.35], color=INK, lw=0.8)
            ticks.append((y, f"{name}: {d}")); y += 1
        y += 0.6
    for k in range(1, 17):
        ax.axvline(k, color=INK2, lw=0.5, ls=":", zorder=0)
    ax.set_yticks([t[0] for t in ticks]); ax.set_yticklabels([t[1] for t in ticks], fontsize=6.5)
    ax.set_ylim(-0.8, y - 0.4); ax.invert_yaxis(); ax.set_xlim(2, 16.5)
    ax.set_xlabel("shaft order (f / f_r)")
    ax.set_title("(a) DAES comb-rule windows (h = 1, 2, 3; black tick = tooth centre) vs integer shaft orders (dotted)",
                 loc="left", fontsize=8, color=INK)
    for i, (c, nominal) in enumerate([("N15_M07_F10", 1500), ("N09_M07_F10", 900)]):
        ax = fig.add_subplot(gs[1 + i])
        rc = [r for r in recs if r["condition"] == c]
        og = np.linspace(0.5, 16.5, 8001)
        mean_db = np.mean([np.interp(og, r["ses_order_axis"], r["ses_db"]) for r in rc], 0)
        W = comb_windows(PADERBORN_6203)
        for d, ws in W.items():
            for w in ws:
                ax.axvspan(w["lo"], w["hi"], color=COL[d], alpha=0.18, lw=0)
        ax.plot(og, mean_db, color=INK, lw=0.6)
        for cls, (mk, col) in MARK.items():
            sel = [r for r in rows if r["condition"] == c and _cls(r["labels"]) == cls and r["order"] <= 16.5]
            if sel:
                ax.scatter([r["order"] for r in sel], [r["mean_db"] for r in sel], marker=mk, s=16, color=col,
                           facecolors="none" if mk in "os^" else col, lw=0.9, label=cls, zorder=3)
        ax.set_xlim(0.5, 16.5)
        ax.set_ylabel("prominence (dB)")
        lab = "b" if i == 0 else "c"
        ax.set_title(f"({lab}) K001-K003 healthy, {c} ({nominal} rpm): mean SES prominence of {len(rc)} whole records, "
                     "windows shaded (blue BPFI, orange BPFO, green 2BSF)", loc="left", fontsize=7.5, color=INK)
        ax.legend(fontsize=6.5, frameon=False, loc="upper right", ncol=4)
    fig.axes[-1].set_xlabel("shaft order (f / f_r)")
    fig.savefig(out / "fig11_comb_windows_census.png", dpi=220, bbox_inches="tight")
    fig.savefig(out / "fig11_comb_windows_census.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
