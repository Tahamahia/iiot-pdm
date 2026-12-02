"""Physics-informed features: evidence at the bearing's kinematic fault orders.

Each 2048-point window is cepstrally pre-whitened, its squared envelope spectrum
(SES) is computed with zero-padding, and the frequency axis is divided by the
shaft frequency so that it is expressed in *orders* (multiples of shaft speed).
In orders, BPFO/BPFI/BSF are fixed numbers set only by bearing geometry, so the
features do not move when speed or load changes.

The SES is normalised by its own median, so every feature is a dimensionless
ratio (scale-free): it does not depend on how strongly a particular specimen
vibrates, only on *where* the periodic impacts are.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import hilbert
from scipy.stats import kurtosis, skew

from ..bearing import BearingGeometry, SKF_6205

NFFT = 16384


def _ses_orders(x: np.ndarray, fs: float, rpm: float, max_order: float = 20.0):
    x = x - x.mean()
    X = np.fft.rfft(x, n=len(x))
    xw = np.fft.irfft(X / (np.abs(X) + 1e-12), n=len(x))            # cepstral pre-whitening
    e2 = np.abs(hilbert(xw)) ** 2
    e2 = (e2 - e2.mean()) * np.hanning(len(e2))
    S = np.abs(np.fft.rfft(e2, n=NFFT))
    orders = np.fft.rfftfreq(NFFT, 1 / fs) / (rpm / 60.0)
    keep = orders <= max_order
    S, orders = S[keep], orders[keep]
    S = S / (np.median(S[(orders > 0.5)]) + 1e-12)
    return orders, S


def feature_names(n_harm: int = 3) -> list[str]:
    names = []
    for t in ("BPFO", "BPFI", "BSF", "2BSF"):
        names += [f"{t}_h{h}" for h in range(1, n_harm + 1)]
    names += ["BPFI_sb", "2BSF_sb", "FTF", "fr_h1"]
    names += ["kurtosis", "crest", "skewness", "impulse", "shape"]
    return names


def kinematic_features(x: np.ndarray, fs: float, rpm: float,
                       bearing: BearingGeometry = SKF_6205, n_harm: int = 3, tol: float = 0.03) -> np.ndarray:
    """Feature vector of one window (see ``feature_names``).

    For each defect order T and harmonic h: log of the largest normalised SES value
    within +/- tol of h*T. Sideband features look for modulation by shaft speed
    (inner race: BPFI +/- 1 order) and by cage speed (ball: 2BSF +/- FTF), which is
    how those defects reveal themselves when they rotate through the load zone.
    """
    o, S = _ses_orders(x, fs, rpm)
    ords = bearing.fault_orders()

    def peak(order):
        m = np.abs(o - order) <= tol * max(order, 1.0)
        return float(np.log(S[m].max())) if m.any() else 0.0

    f = []
    for t in ("BPFO", "BPFI", "BSF", "2BSF"):
        f += [peak(h * ords[t]) for h in range(1, n_harm + 1)]
    f.append(0.5 * (peak(ords["BPFI"] - 1) + peak(ords["BPFI"] + 1)))
    f.append(0.5 * (peak(ords["2BSF"] - ords["FTF"]) + peak(ords["2BSF"] + ords["FTF"])))
    f.append(peak(ords["FTF"]))
    f.append(peak(1.0))
    xc = x - x.mean()
    rms = np.sqrt(np.mean(xc**2)) + 1e-12
    mabs = np.mean(np.abs(xc)) + 1e-12
    pk = np.max(np.abs(xc))
    f += [np.log(kurtosis(xc, fisher=False)), np.log(pk / rms), skew(xc), np.log(pk / mabs), rms / mabs]
    return np.asarray(f, dtype=np.float32)


def batch_features(X: np.ndarray, fs: float, rpm: np.ndarray, **kw) -> np.ndarray:
    return np.stack([kinematic_features(x, fs, r, **kw) for x, r in zip(X, rpm)])
