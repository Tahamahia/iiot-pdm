"""Phase 1 - verify envelope analysis on real CWRU data against bearing theory.

For every 12 kHz drive-end record (60 fault records) and the 4 healthy
baselines (48 kHz, resampled to 12 kHz):
  * compute time-domain condition indicators,
  * compute the squared envelope spectrum with two pre-processing routes
    (spectral-kurtosis band-pass, cepstral pre-whitening),
  * score the evidence at BPFO / BPFI / 2xBSF and diagnose.

Outputs (results/phase1/): records.csv, summary.csv and figures.

Usage:  python scripts/phase1_verify.py --data data/cwru
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pdm.bearing import SKF_6205
from pdm.datasets.cwru import list_records, load_record
from pdm.diagnosis import diagnose
from pdm.dsp.envelope import ses_cpw, ses_sk
from pdm.dsp.features import time_features

FS = 12_000


def analyse(rec, threshold_db):
    ff = SKF_6205.fault_frequencies(rec.rpm)
    row = {"record": rec.label, "fault": rec.fault, "size_in": rec.size_in,
           "position": rec.position or "", "load_hp": rec.load_hp, "rpm": rec.rpm,
           "duration_s": len(rec.signal) / rec.fs}
    row.update(time_features(rec.signal))
    # band must be at least ~2x the highest defect fundamental searched (BPFI)
    f_sk, s_sk, band = ses_sk(rec.signal, rec.fs, min_bandwidth=2.2 * ff["BPFI"])
    f_cp, s_cp = ses_cpw(rec.signal, rec.fs)
    row.update(sk_band_low=band.f_low, sk_band_high=band.f_high, sk_value=band.sk)
    for name, (f, s) in {"sk": (f_sk, s_sk), "cpw": (f_cp, s_cp)}.items():
        d = diagnose(f, s, ff, threshold_db)
        row[f"pred_{name}"] = d.predicted
        for k, ev in d.evidence.items():
            row[f"score_{name}_{k}"] = ev.score
            row[f"fmeas_{name}_{k}"] = ev.f_measured
            row[f"ftheo_{k}"] = ev.f_theory
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/cwru")
    ap.add_argument("--out", default="results/phase1")
    ap.add_argument("--threshold-db", type=float, default=None,
                    help="decision threshold; default = calibrated on healthy records only")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    paths = list_records(a.data, "Normal") + list_records(a.data, "12k_DE")
    recs = [load_record(p, target_fs=FS) for p in paths]

    # pass 1: scores only (threshold irrelevant), pass 2: decide with calibrated threshold
    rows = [analyse(r, threshold_db=np.inf) for r in recs]
    df = pd.DataFrame(rows)
    # decision threshold per method: 3 dB above the strongest defect evidence
    # ever observed on a healthy bearing (calibrated on healthy data only)
    healthy = df[df.fault == "Normal"]
    thr = {}
    for m in ("sk", "cpw"):
        cols = [c for c in df if c.startswith(f"score_{m}_")]
        thr[m] = a.threshold_db if a.threshold_db is not None else float(healthy[cols].to_numpy().max()) + 3.0
    rows = []
    for r in recs:
        row_sk, row_cp = analyse(r, thr["sk"]), analyse(r, thr["cpw"])
        row_sk["pred_cpw"] = row_cp["pred_cpw"]
        rows.append(row_sk)
    df = pd.DataFrame(rows)
    df.to_csv(out / "records.csv", index=False)

    summ = []
    for method in ("sk", "cpw"):
        for fault, g in df.groupby("fault"):
            summ.append({"method": method, "fault": fault, "n": len(g),
                         "correct": int((g[f"pred_{method}"] == fault).sum())})
    s = pd.DataFrame(summ)
    s["accuracy_%"] = (100 * s.correct / s.n).round(1)
    s.to_csv(out / "summary.csv", index=False)
    print("thresholds (dB):", {k: round(v, 2) for k, v in thr.items()})
    print(s.to_string(index=False))
    (out / "thresholds_db.txt").write_text("\n".join(f"{k} {v:.3f}" for k, v in thr.items()) + "\n")


if __name__ == "__main__":
    main()
