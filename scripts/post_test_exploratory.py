"""EXPLORATORY post-test analysis of the Phase 3c final Paderborn test (Amendment 3 (c)).

Everything here is exploratory: it is computed after the single final run, it cannot change any
reported number (results/phase3c/final_test.*, final_test_subsets.*), and nothing in it is used to
choose a setting. The frozen pipeline (configs/final_test_v1.json, its hashed sources and models)
is only read: no new model, no refit, no threshold change. The test split is loaded under the
post-3c policy in CLAUDE.md (owner's authorization; PDM_UNLOCK_TEST=1 set only around this run).
Outputs go to results/phase3c/exploratory/ only, every file headed EXPLORATORY.

Parts
 a) P1 primary, per test bearing x condition: distribution of the per-record max z (median,
    IQR = P25..P75, fraction above the frozen threshold of the condition), the winning channel
    (argmax of z) and the frozen gate table (which teeth are dropped), with the median tooth
    evidence of every tooth. The frozen model (final_test.frozen_model) is applied with
    pdm.p1.apply exactly as in the final run; the per-bearing accuracies must equal the stored
    P1 primary ones (checked). Groups: the 7 bearings below 30 % (KA15, KA22, KA30, KI04, KI14,
    KI17, KI21) vs the 4 detected ones (KA04, KA16, KI16, KI18).
 b) Bearing documentation (results/phase3/e10_bearing_metadata.json, from the dataset's bearing
    profiles) joined with the stored per-bearing accuracies (final_test.jsonl) of P1 primary,
    LogReg_DAES and WDCNN (seeds pooled), and P1's detection rate (fraction of records called
    faulty, either class); mean over the bearings of each documented value.
 c) Limitation (a) of Amendment 3: for each faulty test bearing, record and harmonic h = 1..3, the
    strongest SES peak within +/-3 % of h * BPFI (KI) or h * BPFO (KA) at D = 28.55 mm, located with
    scripts/e10_geometry.record_peaks (same spectrum, same clear-peak criterion: prominence >= 10 dB
    and >= 2 bins from every frozen interferer; a (bearing, condition, h) is used if at least half
    its records are clear). Its offset is reported relative to D = 28.55 mm and D = 29.05 mm
    (off_29 = (1 + off_28) o(28.55) / o(29.05) - 1), and whether it falls inside the tooth window
    [h o (1 - s_max) - 1/(T f_r), h o (1 + eps) + 1/(T f_r)] (orders) of each geometry.
 d) WDCNN on the healthy test bearings: per-window class probabilities (softmax of the frozen
    networks' outputs on the same 2048-sample, 12 kHz windows as the final run; the record votes are
    checked against the stored per-bearing accuracies), and a signal comparison of K004 / K005 with
    K006 and with the dev healthy K001-K003 (and the dev outer-race bearings for reference; all dev
    bearings are in-sample for the frozen networks): RMS and kurtosis of the 12 kHz input, RMS of the
    64 kHz record, power fractions in four bands of the 12 kHz input, and the amplitude of the shaft
    harmonics k f_r, k = 1..5.
 e) One figure from final_test.jsonl only (no data): per-bearing accuracy of P1 primary,
    LogReg_DAES and WDCNN (seeds pooled), bearings grouped by class.

Usage:  PDM_UNLOCK_TEST=1 python scripts/post_test_exploratory.py     (a-e; the owner's authorization)
        python scripts/post_test_exploratory.py --md-only             (EXPLORATORY.md + figure from the jsonl)
Outputs: results/phase3c/exploratory/{post_test_exploratory.jsonl, EXPLORATORY.md,
         fig_per_bearing_accuracy.png, post_test_exploratory.log}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e10_geometry as E10                                       # noqa: E402
from final_test import CONFIG, frozen_model, sha_file                     # noqa: E402

from pdm import p1                                               # noqa: E402
from pdm.datasets import paderborn as P                          # noqa: E402

OUT = Path("results/phase3c/exploratory")
FINAL = Path("results/phase3c/final_test.jsonl")
JSONL = OUT / "post_test_exploratory.jsonl"
FIG = OUT / "fig_per_bearing_accuracy.png"
CLS = ["healthy", "inner", "outer"]
CH = ["BPFI", "BPFO", "2BSF"]
LOW = ["KA15", "KA22", "KA30", "KI04", "KI14", "KI17", "KI21"]     # below 30 % (owner's list)
DET = ["KA04", "KA16", "KI16", "KI18"]                             # detected
HEADER = ("EXPLORATORY (post-test, Amendment 3 (c)): computed after the single final run; cannot change any "
          "reported number; nothing here selects a setting.")
LOG: list[str] = []


def log(msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    LOG.append(line)
    print(line, flush=True)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def q(v) -> dict:
    v = np.asarray(v, float)
    return {"median": float(np.median(v)), "p25": float(np.percentile(v, 25)), "p75": float(np.percentile(v, 75))}


# ---- a) P1 primary internals ------------------------------------------------------------------------
def part_a(D: dict, cfg: dict, final: dict) -> dict:
    model = frozen_model(cfg)
    ev = np.arange(len(D["label"]))
    z, pred = p1.apply(D, ev, model, {})
    rows = [("test", D["bearing"][i], D["cond"][i], int(D["label"][i]), int(p)) for i, p in zip(ev, pred)]
    s = p1.score(rows)
    stored = final["P1 primary"]["per_bearing"]
    same = all(abs(s["per_bearing"][b] - stored[b]) == 0 for b in stored) and s["balanced_acc"] == final["P1 primary"]["balanced_acc"]
    log(f"a) P1 primary recomputed: per-bearing accuracies equal the stored ones: {same}")
    assert same, "P1 primary does not reproduce final_test.jsonl"
    gates = {c: np.array(g, bool) for c, g in cfg["p1"]["gates"][cfg["p1"]["geometry_key"]].items()}
    E = D["E"][cfg["p1"]["geometry_key"]]
    mz = z.max(1)
    bc = []
    for b in sorted(set(D["bearing"])):
        for c in cfg["p1"]["gates"]["inc"]:
            idx = np.flatnonzero((D["bearing"] == b) & (D["cond"] == c))
            thr = model["calibration"][c].thr
            win = Counter(CH[int(k)] for k in z[idx].argmax(1))
            rows_ch = [0] if b.startswith("KI") else ([1] if b.startswith("KA") else [0, 1])
            bc.append({"bearing": b, "class": CLS[p1.class_of(b)], "condition": c, "n": int(len(idx)), "threshold": thr,
                       "max_z": q(mz[idx]), "frac_above_threshold": float(np.mean(mz[idx] > thr)),
                       "accuracy": float(np.mean(pred[idx] == D["label"][idx])),
                       "pred_counts": {CLS[k]: int(np.sum(pred[idx] == k)) for k in range(3)},
                       "winning_channel_all_records": dict(win),
                       "median_z": {CH[k]: float(np.median(z[idx, k])) for k in range(2)},
                       "teeth": {CH[r]: [{"h": h + 1, "gated_out": bool(not gates[c][r, h]),
                                          "median_evidence": float(np.median(E[idx, r, h]))} for h in range(3)]
                                 for r in rows_ch}})
    per_b = {}
    for b in sorted(set(D["bearing"])):
        idx = np.flatnonzero(D["bearing"] == b)
        thr = np.array([model["calibration"][c].thr for c in D["cond"][idx]])
        per_b[b] = {"class": CLS[p1.class_of(b)], "accuracy_stored": stored[b], "max_z": q(mz[idx]),
                    "max_z_minus_threshold": q(mz[idx] - thr), "frac_above_threshold": float(np.mean(mz[idx] > thr)),
                    "detection_rate": float(np.mean(pred[idx] > 0)),
                    "winning_channel_all_records": dict(Counter(CH[int(k)] for k in z[idx].argmax(1))),
                    "group": "below 30 %" if b in LOW else ("detected" if b in DET else "healthy")}
    grp = {}
    for g, bs in (("below 30 %", LOW), ("detected", DET), ("healthy", ["K004", "K005", "K006"])):
        idx = np.flatnonzero(np.isin(D["bearing"], bs))
        thr = np.array([model["calibration"][c].thr for c in D["cond"][idx]])
        grp[g] = {"bearings": bs, "max_z_minus_threshold": q(mz[idx] - thr),
                  "frac_above_threshold": float(np.mean(mz[idx] > thr)), "n_records": int(len(idx))}
    return {"part": "a", "reproduces_stored_P1_primary": same,
            "gate_table": {c: {CH[r]: [h + 1 for h in range(3) if not g[r, h]] for r in range(3)} for c, g in gates.items()},
            "thresholds": {c: cal.thr for c, cal in model["calibration"].items()},
            "per_bearing": per_b, "groups": grp, "per_bearing_condition": bc}


# ---- b) documentation join --------------------------------------------------------------------------
FIELDS = ["manufacturer", "pitch_mm", "method", "mode", "combination", "extent", "characteristic", "arrangement", "n_damages"]


def part_b(final: dict, a: dict) -> dict:
    meta = {r["bearing"]: r for r in json.load(open("results/phase3/e10_bearing_metadata.json"))
            if r.get("split") == "test"}
    acc = {"P1 primary": final["P1 primary"]["per_bearing"], "LogReg_DAES": final["P2"]["LogReg_DAES"]["per_bearing"],
           "WDCNN pooled": final["P2"]["WDCNN seeds pooled"]["per_bearing"]}
    faulty = sorted(b for b in meta if not b.startswith("K0"))
    bear = [{"bearing": b, "class": CLS[p1.class_of(b)], **{f: meta[b][f] for f in FIELDS + ["component"]},
             **{k: v[b] for k, v in acc.items()}, "P1 detection rate": a["per_bearing"][b]["detection_rate"]}
            for b in faulty]
    tables = {}
    for f in FIELDS:
        vals = {}
        for r in bear:
            vals.setdefault(r[f], []).append(r)
        tables[f] = [{"value": v, "bearings": [r["bearing"] for r in rs], "n": len(rs),
                      **{k: float(np.mean([r[k] for r in rs])) for k in list(acc) + ["P1 detection rate"]}}
                     for v, rs in sorted(vals.items())]
    return {"part": "b", "source_metadata": "results/phase3/e10_bearing_metadata.json", "bearings": bear, "by_field": tables}


# ---- c) defect-peak positions vs 28.55 / 29.05 mm ----------------------------------------------------
def peaks_job(args):
    x, rpm, d = args
    fr, T = rpm / 60.0, len(x) / p1.FS
    return [{**r, "fr": fr, "T": T} for r in E10.record_peaks((x, rpm, d))]


def part_c(test: list, cfg: dict) -> dict:
    s, e = cfg["p1"]["s_max"], cfg["p1"]["eps"]
    meta = {r["bearing"]: r for r in json.load(open("results/phase3/e10_bearing_metadata.json")) if r.get("split") == "test"}
    M = [m for m in test if m.label > 0]
    chan = {m.bearing: ("BPFI" if m.bearing.startswith("KI") else "BPFO") for m in M}
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(peaks_job, [(m.x, m.rpm, chan[m.bearing]) for m in M], chunksize=4))
    recs = []
    for m, rr in zip(M, res):
        d = chan[m.bearing]
        for r in rr:
            h, fr, T = r["h"], r["fr"], r["T"]
            fp = (1 + r["off28"] / 100) * h * E10.O28[d]                    # peak, orders
            inwin = {}
            for key, o in (("28.55", E10.O28[d]), ("29.05", E10.O29[d])):
                lo, hi = h * o * (1 - s) - 1 / (T * fr), h * o * (1 + e) + 1 / (T * fr)
                inwin[key] = bool(lo <= fp <= hi)
            recs.append({"bearing": m.bearing, "condition": m.condition, "h": h, "channel": d, "off28": r["off28"],
                         "off29": E10.to29(r["off28"], d), "prom_db": r["prom_db"], "intf_bins": r["intf_bins"],
                         "clear": r["prom_db"] >= E10.MIN_DB and r["intf_bins"] >= E10.MIN_BINS,
                         "in_window_28.55": inwin["28.55"], "in_window_29.05": inwin["29.05"]})
    log(f"c) peaks of {len(M)} faulty test records")
    bch, used = [], []
    keys = sorted({(r["bearing"], r["condition"], r["h"]) for r in recs})
    for b, c, h in keys:
        rs = [r for r in recs if (r["bearing"], r["condition"], r["h"]) == (b, c, h)]
        cl = [r for r in rs if r["clear"]]
        ok = len(cl) >= E10.RECUR * len(rs)
        bch.append({"bearing": b, "condition": c, "h": h, "n": len(rs), "n_clear": len(cl), "used": ok,
                    "median_prom_db": float(np.median([r["prom_db"] for r in rs])),
                    "median_off28": float(np.median([r["off28"] for r in cl])) if cl else None,
                    "median_off29": float(np.median([r["off29"] for r in cl])) if cl else None})
        if ok:
            used += cl
    per_b = {}
    for b in sorted({r["bearing"] for r in recs}):
        u = [r for r in used if r["bearing"] == b]
        al = [r for r in recs if r["bearing"] == b]
        per_b[b] = {"manufacturer": meta[b]["manufacturer"], "documented_pitch_mm": meta[b]["pitch_mm"],
                    "channel": al[0]["channel"], "n_used_teeth": sum(1 for t in bch if t["bearing"] == b and t["used"]),
                    "n_clear_records_used": len(u),
                    "median_off28": float(np.median([r["off28"] for r in u])) if u else None,
                    "median_off29": float(np.median([r["off29"] for r in u])) if u else None,
                    "frac_in_window_28.55": float(np.mean([r["in_window_28.55"] for r in u])) if u else None,
                    "frac_in_window_29.05": float(np.mean([r["in_window_29.05"] for r in u])) if u else None,
                    "all_records_median_prom_db": float(np.median([r["prom_db"] for r in al])),
                    "all_records_frac_clear": float(np.mean([r["clear"] for r in al]))}
    o_windows = {d: {"28.55": [-100 * s, 100 * e], "29.05": [100 * (E10.O29[d] * (1 - s) / E10.O28[d] - 1),
                                                              100 * (E10.O29[d] * (1 + e) / E10.O28[d] - 1)]}
                 for d in ("BPFI", "BPFO")}
    return {"part": "c", "criterion": {"prominence_db_min": E10.MIN_DB, "interferer_bins_min": E10.MIN_BINS,
                                       "recurrence": E10.RECUR, "search_tol": E10.TOL},
            "orders": {"28.55": {d: E10.O28[d] for d in ("BPFI", "BPFO")}, "29.05": {d: E10.O29[d] for d in ("BPFI", "BPFO")}},
            "tooth_window_offsets_pct_without_bin": o_windows, "per_bearing": per_b, "bch": bch}


# ---- d) WDCNN on healthy test bearings ---------------------------------------------------------------
def windows(M: list):
    from scipy.signal import resample_poly
    from e9_p2_dev_cv import WIN
    W, wrec = [], []
    for i, m in enumerate(M):
        x12 = resample_poly(m.x.astype(np.float64), 3, 16).astype(np.float32)
        n = len(x12) // WIN
        W.append(x12[:n * WIN].reshape(n, WIN)); wrec += [i] * n
    return np.concatenate(W), np.array(wrec)


def softmax_all(W: np.ndarray, cfg: dict) -> dict[int, np.ndarray]:
    import torch
    from pdm.models.train import device
    from pdm.models.wdcnn import WDCNN
    out = {}
    for seed, path in zip(cfg["p2"]["wdcnn"]["seeds"], cfg["p2"]["wdcnn"]["files"]):
        net = WDCNN(3, 64)
        net.load_state_dict(torch.load(path, map_location="cpu"))
        net.to(device()).eval()
        pr = []
        with torch.no_grad():
            for i in range(0, len(W), 512):
                xb = torch.as_tensor(W[i:i + 512], dtype=torch.float32, device=device())
                pr.append(torch.softmax(net(xb), 1).cpu().numpy())
        out[seed] = np.concatenate(pr)
    return out


def signal_features(m) -> dict:
    """RMS / kurtosis of the 12 kHz WDCNN input, RMS of the 64 kHz record, power fractions of the
    12 kHz input in 0-0.5, 0.5-1.5, 1.5-3, 3-6 kHz, and the Hann-window amplitude (dB re 1 unit) of the
    shaft harmonics k f_r, k = 1..5 (largest bin within +/- max(3 bins, 0.5 %) of k f_r)."""
    from scipy.signal import resample_poly
    from scipy.stats import kurtosis
    x = m.x.astype(np.float64)
    x12 = resample_poly(x, 3, 16)
    P12 = np.abs(np.fft.rfft(x12 - x12.mean())) ** 2
    f12 = np.fft.rfftfreq(len(x12), 1 / 12000)
    bands = [(0, 500), (500, 1500), (1500, 3000), (3000, 6000)]
    tot = P12.sum()
    w = np.hanning(len(x))
    A = 2 * np.abs(np.fft.rfft((x - x.mean()) * w)) / w.sum()
    f = np.fft.rfftfreq(len(x), 1 / m.fs)
    df, fr = f[1], m.rpm / 60
    harm = []
    for k in range(1, 6):
        tol = max(3 * df, 0.005 * k * fr)
        sel = (f >= k * fr - tol) & (f <= k * fr + tol)
        harm.append(float(20 * np.log10(A[sel].max())))
    return {"rms_12k": float(np.sqrt(np.mean(x12 ** 2))), "kurtosis_12k": float(kurtosis(x12)),
            "rms_64k": float(np.sqrt(np.mean(x ** 2))),
            "band_frac": [float(P12[(f12 >= lo) & (f12 < hi)].sum() / tot) for lo, hi in bands],
            "shaft_harmonics_db": harm}


def part_d(test: list, final: dict, cfg: dict) -> dict:
    W, wrec = windows(test)
    prob = softmax_all(W, cfg)
    # check: record votes reproduce the stored per-bearing accuracies of every seed
    same = {}
    for seed, pw in prob.items():
        votes = np.array([np.bincount(pw[wrec == r].argmax(1), minlength=3).argmax() for r in range(len(test))])
        sc = p1.score([("test", m.bearing, m.condition, m.label, int(v)) for m, v in zip(test, votes)])
        same[f"WDCNN_seed{seed}"] = sc["per_bearing"] == final["P2"][f"WDCNN_seed{seed}"]["per_bearing"]
    log(f"d) WDCNN record votes reproduce the stored per-bearing accuracies: {same}")
    assert all(same.values()), "WDCNN does not reproduce final_test.jsonl"
    hb = ["K004", "K005", "K006"]
    wb = np.array([test[r].bearing for r in wrec])
    wc = np.array([test[r].condition for r in wrec])
    probs = []
    for b in hb:
        for c in [None] + list(P.split_config()["conditions"]):
            sel = (wb == b) if c is None else (wb == b) & (wc == c)
            ent = {"bearing": b, "condition": c or "all", "n_windows_per_seed": int(sel.sum())}
            for seed, pw in prob.items():
                ent[f"seed{seed}"] = {"mean_prob": [float(v) for v in pw[sel].mean(0)],
                                      "frac_windows_argmax": [float(np.mean(pw[sel].argmax(1) == k)) for k in range(3)],
                                      "median_p_outer": float(np.median(pw[sel][:, 2]))}
            probs.append(ent)
    del W
    # signal features: test healthy + dev healthy + dev outer (reference)
    dev = P.load("dev", bearings_only=["K001", "K002", "K003", "KA01", "KA03", "KA05", "KA06", "KA07", "KA09"])
    recs = [m for m in test if m.label == 0] + dev
    with ProcessPoolExecutor(8) as ex:
        feats = list(ex.map(signal_features, recs, chunksize=4))
    log(f"d) signal features of {len(recs)} records")
    per_b = {}
    for b in sorted({m.bearing for m in recs}):
        F = [f for m, f in zip(recs, feats) if m.bearing == b]
        per_b[b] = {"split": "test" if b in hb else "dev", "n": len(F),
                    "rms_12k": q([f["rms_12k"] for f in F]), "kurtosis_12k": q([f["kurtosis_12k"] for f in F]),
                    "rms_64k": q([f["rms_64k"] for f in F]),
                    "band_frac_median": [float(np.median([f["band_frac"][k] for f in F])) for k in range(4)],
                    "shaft_harmonics_db_median": [float(np.median([f["shaft_harmonics_db"][k] for f in F])) for k in range(5)]}
    per_bc = []
    for b in sorted({m.bearing for m in recs}):
        for c in P.split_config()["conditions"]:
            F = [f for m, f in zip(recs, feats) if m.bearing == b and m.condition == c]
            per_bc.append({"bearing": b, "condition": c, "rms_12k_median": float(np.median([f["rms_12k"] for f in F])),
                           "shaft_harmonics_db_median": [float(np.median([f["shaft_harmonics_db"][k] for f in F])) for k in range(5)]})
    return {"part": "d", "reproduces_stored_WDCNN": same, "window": "2048 samples at 12 kHz (resample_poly 3/16), non-overlapping",
            "bands_hz": [[0, 500], [500, 1500], [1500, 3000], [3000, 6000]],
            "note_in_sample": "K001-K003 and the dev KA bearings were in the frozen networks' training data.",
            "probabilities": probs, "signal_per_bearing": per_b, "signal_per_bearing_condition": per_bc}


# ---- e) figure ------------------------------------------------------------------------------------------
def part_e() -> dict:
    """Per-bearing accuracy of three methods from final_test.jsonl only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    final = json.loads(FINAL.read_text(encoding="utf-8"))
    meth = {"P1 primary": final["P1 primary"]["per_bearing"],
            "P2 LogReg_DAES": final["P2"]["LogReg_DAES"]["per_bearing"],
            "P2 WDCNN (seeds pooled)": final["P2"]["WDCNN seeds pooled"]["per_bearing"]}
    order = sorted(meth["P1 primary"], key=lambda b: (p1.class_of(b), b))
    colors = ["#257de0", "#f47230", "#00b894"]          # categorical slots 1-3 (validated, light surface)
    xs, x, prev = [], 0.0, None
    for b in order:
        if prev is not None and p1.class_of(b) != prev:
            x += 0.8
        xs.append(x); x += 1.0; prev = p1.class_of(b)
    xs = np.array(xs)
    fig, ax = plt.subplots(figsize=(12, 4.6), dpi=150)
    bw = 0.27
    for k, (name, acc) in enumerate(meth.items()):
        ax.bar(xs + (k - 1) * (bw + 0.02), [100 * acc[b] for b in order], bw, color=colors[k], label=name,
               edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_xticks(xs, order)
    ax.set_ylim(0, 105)
    ax.set_ylabel("per-bearing accuracy (%)", color="#191919")
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.8, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#999999")
    ax.tick_params(colors="#666666")
    for c in range(3):
        xc = xs[[p1.class_of(b) == c for b in order]]
        ax.text(xc.mean(), -16, CLS[c], ha="center", va="top", fontsize=10, color="#191919", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=False, fontsize=9)
    ax.set_title("EXPLORATORY: per-bearing accuracy on the Paderborn test split (from results/phase3c/final_test.jsonl)",
                 fontsize=10, color="#191919", pad=26)
    fig.subplots_adjust(bottom=0.2)
    fig.savefig(FIG, bbox_inches="tight")
    plt.close(fig)
    return {"part": "e", "figure": FIG.as_posix(), "source": FINAL.as_posix(), "source_sha256": sha(FINAL),
            "plotted_per_bearing": {k: {b: v[b] for b in order} for k, v in meth.items()}}


# ---- report -------------------------------------------------------------------------------------------
def pct(v):
    return "–" if v is None else f"{100 * v:.1f}"


def write_md():
    lines = [json.loads(l) for l in JSONL.read_text(encoding="utf-8").splitlines()]
    H = lines[0]
    by = {l["part"]: (i + 1, l) for i, l in enumerate(lines) if "part" in l}
    la, a = by["a"]; lb, b = by["b"]; lc, c = by["c"]; ld, d = by["d"]
    e = part_e()
    L = ["# EXPLORATORY: post-test analysis of the Phase 3c final Paderborn test", "",
         f"**{HEADER}**", "",
         f"Generated by `scripts/post_test_exploratory.py` from `{JSONL.as_posix()}` (line numbers below refer to it). "
         f"Source of the reported numbers: `{FINAL.as_posix()}` (sha256 {H['final_test_sha256'][:12]}), unchanged. "
         f"Config `{H['config']}` (sha256 of the checked-out bytes {H['config_sha256'][:12]}; LF-normalised as in "
         f"`final_test.md`: {sha_file(CONFIG)[:12]}) only read; HEAD {H['head'][:7]}; runtime "
         f"{H['runtime_s'] / 60:.1f} min. Checks: P1 primary recomputed from the frozen model reproduces the stored per-bearing "
         f"accuracies: **{a['reproduces_stored_P1_primary']}** (line {la}); WDCNN record votes reproduce them for every seed: "
         f"**{all(d['reproduces_stored_WDCNN'].values())}** (line {ld}). The Amendment 3 limitations and S1 / S2 are in "
         "`results/phase3/NOTES.md`; nothing here revises them.", ""]
    # a
    L += [f"## a) P1 primary: max z against the frozen threshold (line {la})", "",
          "Frozen gate table (teeth dropped by the gate check, same for every bearing of a condition; "
          f"line {la}, `gate_table`), and the frozen threshold per condition (`thresholds`):", "",
          "| Condition | threshold | BPFI teeth dropped | BPFO teeth dropped | 2BSF teeth dropped |", "|---|---|---|---|---|"]
    for cnd, g in a["gate_table"].items():
        L.append(f"| {cnd} | {a['thresholds'][cnd]:.3f} | {', '.join(f'h{h}' for h in g['BPFI']) or 'none'} | "
                 f"{', '.join(f'h{h}' for h in g['BPFO']) or 'none'} | {', '.join(f'h{h}' for h in g['2BSF']) or 'none'} |")
    L += ["", "Per bearing, all conditions (`per_bearing`): max z median [P25, P75], max z − threshold median, fraction "
          "of records above the threshold, P1 detection rate (called faulty, either class), stored accuracy, winning "
          "channel counts over all records.", "",
          "| Bearing | group | max z median [P25, P75] | max z − thr. median | above thr. (%) | detection (%) | accuracy (%) | winning channel |",
          "|---|---|---|---|---|---|---|---|"]
    for grp in ("healthy", "detected", "below 30 %"):
        for bb, v in a["per_bearing"].items():
            if v["group"] == grp:
                m = v["max_z"]
                L.append(f"| {bb} | {grp} | {m['median']:.2f} [{m['p25']:.2f}, {m['p75']:.2f}] | "
                         f"{v['max_z_minus_threshold']['median']:+.2f} | {pct(v['frac_above_threshold'])} | "
                         f"{pct(v['detection_rate'])} | {pct(v['accuracy_stored'])} | "
                         f"{', '.join(f'{k} {n}' for k, n in sorted(v['winning_channel_all_records'].items()))} |")
    L += ["", "Groups (`groups`): max z − threshold over all records of the group.", "",
          "| Group | bearings | records | max z − thr. median [P25, P75] | above thr. (%) |", "|---|---|---|---|---|"]
    for gname, g in a["groups"].items():
        m = g["max_z_minus_threshold"]
        L.append(f"| {gname} | {', '.join(g['bearings'])} | {g['n_records']} | {m['median']:+.2f} [{m['p25']:+.2f}, {m['p75']:+.2f}] | "
                 f"{pct(g['frac_above_threshold'])} |")
    L += ["", "Per faulty bearing × condition (`per_bearing_condition`): max z median [P25, P75], fraction above the "
          "threshold, accuracy, and the median tooth evidence (log level, clipped to [−3, 8]) of the bearing's own "
          "channel at h1 / h2 / h3, a dropped tooth marked ×.", "",
          "| Bearing | condition | max z median [P25, P75] | above thr. (%) | accuracy (%) | own channel | evidence h1 / h2 / h3 | winning channel |",
          "|---|---|---|---|---|---|---|---|"]
    for r in a["per_bearing_condition"]:
        if r["class"] == "healthy":
            continue
        ch = "BPFI" if r["class"] == "inner" else "BPFO"
        t = " / ".join(f"{x['median_evidence']:.2f}{' ×' if x['gated_out'] else ''}" for x in r["teeth"][ch])
        m = r["max_z"]
        L.append(f"| {r['bearing']} | {r['condition']} | {m['median']:.2f} [{m['p25']:.2f}, {m['p75']:.2f}] | "
                 f"{pct(r['frac_above_threshold'])} | {pct(r['accuracy'])} | {ch} | {t} | "
                 f"{', '.join(f'{k} {n}' for k, n in sorted(r['winning_channel_all_records'].items()))} |")
    # b
    L += ["", f"## b) Detection against the bearing documentation (line {lb})", "",
          "Faulty test bearings only; documentation from `results/phase3/e10_bearing_metadata.json` (dataset bearing "
          "profiles). Accuracies are the stored per-bearing values of `final_test.jsonl`; P1 detection = fraction of "
          "records called faulty (either class), from part a. Values are means over the bearings of each group; with "
          "1–6 bearings per value these are descriptions, not tests.", "",
          "| Bearing | class | maker | D (mm) | mode | combination | extent | characteristic | arrangement | P1 primary (%) | P1 detection (%) | LogReg (%) | WDCNN (%) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in b["bearings"]:
        L.append(f"| {r['bearing']} | {r['class']} | {r['manufacturer']} | {r['pitch_mm']} | {r['mode']} | {r['combination']} | "
                 f"{r['extent']} | {r['characteristic']} | {r['arrangement']} | {pct(r['P1 primary'])} | "
                 f"{pct(r['P1 detection rate'])} | {pct(r['LogReg_DAES'])} | {pct(r['WDCNN pooled'])} |")
    for f, rows in b["by_field"].items():
        L += ["", f"By `{f}` (`by_field.{f}`):", "",
              "| Value | n | bearings | P1 primary (%) | P1 detection (%) | LogReg (%) | WDCNN (%) |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['value'] or '(empty)'} | {r['n']} | {', '.join(r['bearings'])} | {pct(r['P1 primary'])} | "
                     f"{pct(r['P1 detection rate'])} | {pct(r['LogReg_DAES'])} | {pct(r['WDCNN pooled'])} |")
    # c
    w = c["tooth_window_offsets_pct_without_bin"]
    L += ["", f"## c) Limitation (a): defect-peak position vs D = 28.55 mm and D = 29.05 mm (line {lc})", "",
          "Strongest SES peak within ±3 % of h·BPFI (KI) or h·BPFO (KA) at D = 28.55 mm, h = 1..3, located and screened "
          "as in `scripts/e10_geometry.py` (clear = prominence ≥ 10 dB and ≥ 2 bins from every frozen interferer; a "
          "(bearing, condition, h) is used if at least half its records are clear). Offsets in % of the predicted "
          "frequency; the frozen tooth window spans "
          f"[{w['BPFI']['28.55'][0]:+.2f}, {w['BPFI']['28.55'][1]:+.2f}] % around the 28.55 mm line (± 1 bin more), and the "
          f"same window around the 29.05 mm line spans [{w['BPFI']['29.05'][0]:+.2f}, {w['BPFI']['29.05'][1]:+.2f}] % (BPFI) and "
          f"[{w['BPFO']['29.05'][0]:+.2f}, {w['BPFO']['29.05'][1]:+.2f}] % (BPFO) in 28.55 mm terms (`tooth_window_offsets_pct_without_bin`).", "",
          "| Bearing | maker | documented D (mm) | channel | used teeth | clear records | median offset vs 28.55 (%) | vs 29.05 (%) | "
          "in 28.55 window (%) | in 29.05 window (%) | all records: clear (%) | median prominence (dB) | P1 accuracy (%) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    acc = {r["bearing"]: r["P1 primary"] for r in b["bearings"]}
    for bb, v in c["per_bearing"].items():
        o28 = "–" if v["median_off28"] is None else f"{v['median_off28']:+.2f}"
        o29 = "–" if v["median_off29"] is None else f"{v['median_off29']:+.2f}"
        L.append(f"| {bb} | {v['manufacturer']} | {v['documented_pitch_mm']} | {v['channel']} | {v['n_used_teeth']} | "
                 f"{v['n_clear_records_used']} | {o28} | {o29} | {pct(v['frac_in_window_28.55'])} | {pct(v['frac_in_window_29.05'])} | "
                 f"{pct(v['all_records_frac_clear'])} | {v['all_records_median_prom_db']:.1f} | {pct(acc[bb])} |")
    L += ["", "Per (bearing, condition, h) used (`bch`, used = true): clear records / n, median offset vs 28.55 / 29.05 mm.", "",
          "| Bearing | condition | h | clear / n | median prominence (dB) | offset vs 28.55 (%) | vs 29.05 (%) |", "|---|---|---|---|---|---|---|"]
    for t in c["bch"]:
        if t["used"]:
            L.append(f"| {t['bearing']} | {t['condition']} | {t['h']} | {t['n_clear']} / {t['n']} | {t['median_prom_db']:.1f} | "
                     f"{t['median_off28']:+.2f} | {t['median_off29']:+.2f} |")
    # d
    L += ["", f"## d) WDCNN: why K004 / K005 are called outer (line {ld})", "",
          f"Window: {d['window']}. Softmax of the frozen networks per window (`probabilities`); mean over all windows "
          "of the bearing (all conditions).", "",
          "| Bearing | seed | windows | mean p(healthy) | mean p(inner) | mean p(outer) | windows argmax outer (%) | median p(outer) |",
          "|---|---|---|---|---|---|---|---|"]
    for r in d["probabilities"]:
        if r["condition"] != "all":
            continue
        for sd in ("seed0", "seed1", "seed2"):
            p = r[sd]
            L.append(f"| {r['bearing']} | {sd} | {r['n_windows_per_seed']} | {p['mean_prob'][0]:.3f} | {p['mean_prob'][1]:.3f} | "
                     f"{p['mean_prob'][2]:.3f} | {pct(p['frac_windows_argmax'][2])} | {p['median_p_outer']:.3f} |")
    L += ["", "Per condition, seed 0 (`probabilities`, condition ≠ all): windows argmax outer (%).", "",
          "| Bearing | " + " | ".join(P.split_config()["conditions"]) + " |", "|---|" + "---|" * 4]
    for bb in ("K004", "K005", "K006"):
        cells = [pct(r["seed0"]["frac_windows_argmax"][2]) for r in d["probabilities"] if r["bearing"] == bb and r["condition"] != "all"]
        L.append(f"| {bb} | " + " | ".join(cells) + " |")
    L += ["", "Signals (`signal_per_bearing`; median over the bearing's 80 records). " + d["note_in_sample"]
          + " Units as stored in the dataset; harmonic amplitudes in dB re 1 unit.", "",
          "| Bearing | split | RMS 12 kHz median [P25, P75] | kurtosis 12 kHz | RMS 64 kHz | power 0–0.5 / 0.5–1.5 / 1.5–3 / 3–6 kHz (%) | "
          "1× / 2× / 3× / 4× / 5× f_r (dB) |", "|---|---|---|---|---|---|---|"]
    for bb, v in d["signal_per_bearing"].items():
        r12 = v["rms_12k"]
        L.append(f"| {bb} | {v['split']} | {r12['median']:.3f} [{r12['p25']:.3f}, {r12['p75']:.3f}] | {v['kurtosis_12k']['median']:.2f} | "
                 f"{v['rms_64k']['median']:.3f} | {' / '.join(f'{100 * x:.1f}' for x in v['band_frac_median'])} | "
                 f"{' / '.join(f'{x:.1f}' for x in v['shaft_harmonics_db_median'])} |")
    L += ["", f"## e) Figure (line {by['e'][0] if 'e' in by else '–'})", "",
          f"`{e['figure']}`: per-bearing accuracy of P1 primary, P2 LogReg_DAES and P2 WDCNN (seeds pooled), bearings "
          "grouped by class, drawn from `final_test.jsonl` only (no data loaded). The numbers it shows are the "
          "per-bearing tables of `results/phase3c/final_test.md`.", ""]
    L += summary(a, b, c, d, la, lb, lc, ld)
    (OUT / "EXPLORATORY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return e


def summary(a, b, c, d, la, lb, lc, ld) -> list[str]:
    """Plain statements generated from the jsonl lines (no interpretation beyond what the numbers say)."""
    g = a["groups"]
    S = ["## Summary (generated from the lines above)", ""]
    S.append(f"* a) Max z − threshold, median over records: below-30 % group {g['below 30 %']['max_z_minus_threshold']['median']:+.2f} "
             f"({pct(g['below 30 %']['frac_above_threshold'])} % of records above the threshold), detected group "
             f"{g['detected']['max_z_minus_threshold']['median']:+.2f} ({pct(g['detected']['frac_above_threshold'])} %), healthy "
             f"{g['healthy']['max_z_minus_threshold']['median']:+.2f} ({pct(g['healthy']['frac_above_threshold'])} %) (line {la}, `groups`).")
    hit = [bb for bb in LOW if a["per_bearing"][bb]["detection_rate"] > a["per_bearing"][bb]["accuracy_stored"] + 0.05]
    S.append("* a) Below-30 % bearings whose P1 detection rate exceeds their accuracy by more than 5 pp (called faulty, wrong "
             f"class): {', '.join(hit) if hit else 'none'} (line {la}, `per_bearing`).")
    S.append("* a) Teeth dropped by the frozen gates (BPFI / BPFO / 2BSF): " + "; ".join(
        f"{cn} " + " / ".join(",".join(f"h{h}" for h in g[ch]) or "none" for ch in CH) for cn, g in a["gate_table"].items())
        + f" (line {la}, `gate_table`).")
    man = {r["value"]: r for r in b["by_field"]["manufacturer"]}
    S.append("* b) Mean P1 primary accuracy by maker: " + "; ".join(f"{k} {pct(v['P1 primary'])} % (n = {v['n']})" for k, v in man.items())
             + f" (line {lb}, `by_field.manufacturer`).")
    pb = c["per_bearing"]
    used = {k: v for k, v in pb.items() if v["median_off28"] is not None}
    S.append(f"* c) Faulty test bearings with at least one used (clear, recurrent) tooth: {len(used)} of {len(pb)} "
             f"({', '.join(used) if used else 'none'}) (line {lc}, `per_bearing`).")
    for k, v in used.items():
        S.append(f"  * {k} ({v['manufacturer']}, D {v['documented_pitch_mm']} mm, {v['channel']}): median offset "
                 f"{v['median_off28']:+.2f} % vs 28.55 mm, {v['median_off29']:+.2f} % vs 29.05 mm; inside the frozen 28.55 mm "
                 f"window {pct(v['frac_in_window_28.55'])} %, inside a 29.05 mm window {pct(v['frac_in_window_29.05'])} %.")
    pr = {r["bearing"]: r for r in d["probabilities"] if r["condition"] == "all"}
    S.append("* d) Mean p(outer) over windows (seed 0 / 1 / 2): " + "; ".join(
        f"{k} {' / '.join(f'{pr[k][s]['mean_prob'][2]:.2f}' for s in ('seed0', 'seed1', 'seed2'))}" for k in ("K004", "K005", "K006"))
        + f" (line {ld}, `probabilities`).")
    sp = d["signal_per_bearing"]
    S.append("* d) Median RMS of the 12 kHz input: " + "; ".join(f"{k} {sp[k]['rms_12k']['median']:.3f}" for k in sp)
             + f" (line {ld}, `signal_per_bearing`).")
    S.append("* d) Median 1× f_r amplitude (dB): " + "; ".join(f"{k} {sp[k]['shaft_harmonics_db_median'][0]:.1f}" for k in sp) + ".")
    S.append("* d) Median kurtosis of the 12 kHz input: " + "; ".join(f"{k} {sp[k]['kurtosis_12k']['median']:.2f}" for k in sp) + ".")
    S.append("* d) Median power share 3–6 kHz (%): " + "; ".join(f"{k} {100 * sp[k]['band_frac_median'][3]:.1f}" for k in sp) + ".")
    S.append("* d) Mean of the median 2×–5× f_r amplitudes (dB): "
             + "; ".join(f"{k} {np.mean(sp[k]['shaft_harmonics_db_median'][1:]):.1f}" for k in sp) + ".")
    return S + [""]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--md-only", action="store_true", help="rewrite EXPLORATORY.md and the figure from the jsonl")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.md_only:
        write_md()
        print((OUT / "EXPLORATORY.md").read_text(encoding="utf-8"))
        return
    t0 = time.time()
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    final = json.loads(FINAL.read_text(encoding="utf-8"))
    sha_before = sha(FINAL)
    log("EXPLORATORY post-test analysis; the test split is loaded under the post-3c policy (CLAUDE.md)")
    geoms = {"inc": p1.geometries()["inc"]}
    test = P.load("test", side=("speed",))
    D = p1.build(test, geoms)
    log(f"P1 features of {len(test)} test records")
    A = part_a(D, cfg, final)
    B = part_b(final, A)
    C = part_c(test, cfg)
    Dd = part_d(test, final, cfg)
    assert sha(FINAL) == sha_before, "final_test.jsonl changed"
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    hdr = {"EXPLORATORY": HEADER, "final_test_sha256": sha_before, "config": CONFIG.as_posix(),
           "config_sha256": sha(CONFIG), "head": head, "runtime_s": time.time() - t0}
    log(f"all parts computed in {hdr['runtime_s'] / 60:.1f} min; writing to {OUT.as_posix()}/")
    JSONL.write_text("\n".join(json.dumps(x, default=float) for x in (hdr, A, B, C, Dd)) + "\n", encoding="utf-8")
    e = write_md()
    with JSONL.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(e) + "\n")
    write_md()                                    # again, now with the figure's line number
    (OUT / "post_test_exploratory.log").write_text("EXPLORATORY\n" + "\n".join(LOG) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
