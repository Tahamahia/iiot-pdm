"""Rule-based bearing diagnosis from the squared envelope spectrum (SES).

For each candidate defect (BPFO, BPFI, 2xBSF) we locate the fundamental
inside a tolerance window around its theoretical value (rolling elements slip
by 1-2 %, so the true rate is never exact), then look for harmonics at
integer multiples of the *measured* fundamental. Each peak is compared with
the local noise floor (median of the SES around it):

    prominence_h = 20 log10( peak_h / median_noise_h )   [dB]

The defect score is the mean prominence of the first three harmonics. The
defect with the highest score is reported if it exceeds a threshold; below it
the bearing is declared healthy.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CANDIDATES = {"OR": "BPFO", "IR": "BPFI", "B": "2BSF"}


@dataclass
class DefectEvidence:
    target: str
    f_theory: float
    f_measured: float
    prominences_db: list[float]

    @property
    def score(self) -> float:
        return float(np.mean(self.prominences_db))


def _prominence(f, s, f_center, half_win, noise_half=12.0):
    win = (f >= f_center - half_win) & (f <= f_center + half_win)
    if not win.any():
        return f_center, 0.0
    i = np.flatnonzero(win)[np.argmax(s[win])]
    ring = (np.abs(f - f[i]) <= noise_half) & ~win
    noise = np.median(s[ring]) if ring.any() else np.median(s)
    return float(f[i]), float(20 * np.log10(s[i] / (noise + 1e-30)))


def defect_evidence(
    f: np.ndarray, s: np.ndarray, f_theory: float, target: str,
    tol: float = 0.02, n_harmonics: int = 3,
) -> DefectEvidence:
    df = f[1] - f[0]
    f1, p1 = _prominence(f, s, f_theory, tol * f_theory)
    proms = [p1]
    for h in range(2, n_harmonics + 1):
        _, ph = _prominence(f, s, h * f1, max(2.5 * df, 0.004 * h * f1))
        proms.append(ph)
    return DefectEvidence(target, f_theory, f1, proms)


@dataclass
class Diagnosis:
    predicted: str                  # "IR" | "OR" | "B" | "Normal"
    evidence: dict[str, DefectEvidence]

    @property
    def scores(self) -> dict[str, float]:
        return {k: v.score for k, v in self.evidence.items()}


def diagnose(f: np.ndarray, s: np.ndarray, fault_freqs: dict[str, float], threshold_db: float) -> Diagnosis:
    ev = {k: defect_evidence(f, s, fault_freqs[t], t) for k, t in CANDIDATES.items()}
    best = max(ev, key=lambda k: ev[k].score)
    pred = best if ev[best].score >= threshold_db else "Normal"
    return Diagnosis(pred, ev)
