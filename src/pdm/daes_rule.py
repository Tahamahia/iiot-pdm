"""Training-free DAES comb rule (moved unchanged from scripts/e6_daes_dev.py, Part B).

Evidence. For each defect channel of the DAES (BPFI, BPFO, 2BSF; see pdm.dsp.daes), the comb
evidence is the mean over the harmonics h = 1, 2, 3 of the largest DAES value within ±(1+h)
cells of u = h. The tolerance grows with h because rolling elements slip by 1-2 %. A defect
shows up as a comb of peaks at u = 1, 2, 3 in its own channel.

Detection, calibrated on healthy windows only (a commissioning baseline, no fault labels). Each
channel's evidence is standardised with the mean and SD of the healthy calibration windows:
z = (evidence - mean) / SD. The threshold is the 99th percentile, over the calibration windows,
of the largest z of each window. A window whose largest z exceeds the threshold is faulty.

Typing. A faulty window gets the class of its strongest channel: BPFI -> inner race (1),
BPFO -> outer race (2), 2BSF -> ball (3). Otherwise it is healthy (0). Class indices follow
protocols.CLASSES_4.
"""
from __future__ import annotations

import numpy as np

from .dsp.daes import harmonic_index


def comb(D: np.ndarray) -> np.ndarray:
    """Comb evidence per channel: mean over h = 1..3 of the largest DAES value within
    +/-(1+h) cells of u = h. Shape (..., 3)."""
    out = []
    for h in (1, 2, 3):
        c, w = harmonic_index(h), 1 + h
        out.append(D[..., c - w:c + w + 1].max(-1))
    return np.mean(out, 0)


class CombRule:
    """Healthy-calibrated detection + strongest-channel typing on comb evidence (see module doc)."""

    def __init__(self, percentile: float = 99.0):
        self.percentile = percentile

    def fit(self, cal) -> "CombRule":
        """cal: comb evidence of the healthy calibration windows, shape (n, 3)."""
        cal = np.array(cal)
        self.mu, self.sd = cal.mean(0), cal.std(0) + 1e-6
        self.threshold = float(np.percentile(((cal - self.mu) / self.sd).max(1), self.percentile))
        return self

    def z(self, C: np.ndarray) -> np.ndarray:
        """Standardised evidence, shape (..., 3)."""
        return (C - self.mu) / self.sd

    def predict(self, C: np.ndarray) -> np.ndarray:
        """Class per window (0 healthy, 1 inner, 2 outer, 3 ball) from comb evidence (n, 3)."""
        z = self.z(np.asarray(C))
        return np.where(z.max(-1) > self.threshold, 1 + z.argmax(-1), 0)
