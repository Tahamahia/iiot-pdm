"""Remedies for interference in the defect-aligned envelope spectrum (E8, A3).

Every function here works on one record and reproduces the DAES pipeline (pdm.dsp.daes) step by
step, so that a remedy can be inserted at the step it acts on:

  x --(R1b: TSA residual, angle domain)--> CPW --(R6: band mask on the whitened spectrum)-->
  squared envelope --> SES S(f) --(R1 / R2: notches)--> L = log(S / median) --> evidence
  (DAES comb cells, or R3: slip-aware tooth intervals).

With no remedy, cells_evidence(spectrum(x, fs), ...) equals pdm.daes_rule.comb applied to
pdm.dsp.daes.daes(x, fs, rpm, bearing) per harmonic (checked in scripts/e8_remedies.py).
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import hilbert

from .daes import DEFECTS, grid, harmonic_index


def spectrum(x: np.ndarray, fs: float, band: tuple[float, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """SES of the DAES pipeline: CPW, squared envelope, Hann, |FFT| zero-padded to the next power of
    two of 8 len(x) (as pdm.dsp.daes.daes). band = (f_lo, f_hi) in the units of fs (R6): the
    pre-whitened spectrum X/|X| is set to zero outside the band before the envelope, i.e. an ideal
    band-pass applied after whitening (a band-pass before whitening would be undone by it).
    Returns (frequency axis, S)."""
    nfft = int(2 ** np.ceil(np.log2(8 * len(x))))
    x = x - x.mean()
    X = np.fft.rfft(x)
    W = X / (np.abs(X) + 1e-12)
    if band is not None:
        f0 = np.fft.rfftfreq(len(x), 1.0 / fs)
        W = W * ((f0 >= band[0]) & (f0 <= band[1]))
    xw = np.fft.irfft(W, n=len(x))
    e2 = np.abs(hilbert(xw)) ** 2
    e2 = (e2 - e2.mean()) * np.hanning(len(e2))
    return np.fft.rfftfreq(nfft, 1.0 / fs), np.abs(np.fft.rfft(e2, nfft))


def tsa_residual(x: np.ndarray, fs: float, speed_rpm: np.ndarray, speed_fs: float) -> tuple[np.ndarray, int]:
    """R1b: residual of the time-synchronous average, in the angle domain.

    The shaft angle theta(t) (revolutions) is the integral of the measured speed f_r(t) = rpm/60.
    The record is resampled (cubic spline) onto M = round(fs / mean f_r) equally spaced angles per
    revolution, over the whole number R of revolutions it contains: x(theta_j), theta_j = j / M.
    The synchronous average a(theta) = (1/R) sum_n x(theta + n) is what repeats every revolution:
    the machine (unbalance, misalignment, gear and shaft harmonics, anything locked to the shaft).
    The residual r(theta) = x(theta) - a(theta) keeps what does not repeat exactly every
    revolution, in particular the bearing impacts: rolling elements slip, so their impact times
    drift relative to the shaft angle and do not survive the average.

    Returns (r, M); r is sampled in angle, M samples per revolution, so a spectrum of r with
    "fs" = M has its axis in shaft orders."""
    ts = np.arange(len(speed_rpm)) / speed_fs
    fr = speed_rpm.astype(np.float64) / 60.0
    theta_s = np.concatenate([[0.0], np.cumsum(0.5 * (fr[1:] + fr[:-1]) * np.diff(ts))])
    tx = np.arange(len(x)) / fs
    theta = np.interp(tx, ts, theta_s)                       # angle of every vibration sample
    M = int(round(fs / fr.mean()))
    R = int(np.floor(theta[-1] - theta[0]))
    th = theta[0] + np.arange(R * M) / M
    tj = np.interp(th, theta, tx)                            # time at each angle sample
    xa = CubicSpline(tx, x.astype(np.float64))(tj)
    a = xa.reshape(R, M).mean(0)
    return xa - np.tile(a, R), M


def notch(f: np.ndarray, S: np.ndarray, lines: np.ndarray, half: float, med_half: float) -> np.ndarray:
    """Replace the bins within +/-half of every line by the local median of S over +/-med_half
    around that line (R1: lines = k f_r; R2: lines fixed in Hz). half = 2 Delta f covers the main
    lobe of the Hann window, Delta f = 1/T. Units of f, lines, half, med_half must agree."""
    S = S.copy()
    df = f[1] - f[0]
    for c in lines:
        i0, i1 = np.searchsorted(f, [c - med_half, c + med_half])
        if i1 - i0 < 3:
            continue
        m = np.median(S[i0:i1])
        j0, j1 = np.searchsorted(f, [c - half, c + half + df / 2])
        S[j0:j1] = m
    return S


def log_level(f: np.ndarray, S: np.ndarray, fr: float) -> np.ndarray:
    """L(f) = log(S / median of S over 0.5 .. 25 shaft orders), as in pdm.dsp.daes.daes."""
    band = (f >= 0.5 * fr) & (f <= 25.0 * fr)
    return np.log(S / (np.median(S[band]) + 1e-12) + 1e-12)


def cells_evidence(f: np.ndarray, L: np.ndarray, fr: float, orders: dict, n_harm_grid: int = 4, ppu: int = 32,
                   u_min: float = 0.25, clip=(-3.0, 8.0)) -> np.ndarray:
    """Per channel and harmonic h = 1..3: the DAES comb-rule value, i.e. the largest DAES cell within
    +/-(1+h) cells of u = h (pdm.daes_rule.comb before the mean over h). Shape (3 channels, 3 h)."""
    edges = grid(n_harm_grid, ppu, u_min)
    out = np.empty((len(DEFECTS), 3))
    for c, d in enumerate(DEFECTS):
        idx = np.minimum(np.searchsorted(f, edges * orders[d] * fr), len(L) - 1)
        D = np.clip(np.maximum.reduceat(L, idx)[:-1].astype(np.float32), *clip)
        for h in (1, 2, 3):
            k, w = harmonic_index(h, ppu=ppu, u_min=u_min), 1 + h
            out[c, h - 1] = D[k - w:k + w + 1].max()
    return out


def tooth_evidence(f: np.ndarray, L: np.ndarray, fr: float, orders: dict, s_max: float, eps: float, T: float,
                   clip=(-3.0, 8.0)) -> np.ndarray:
    """R3: per channel and harmonic, the largest L inside the slip-aware tooth interval
    [h o_d (1 - s_max) - D, h o_d (1 + eps) + D] (orders; D = 1/(T f_r), one bin), see
    pdm.diagnosability.tooth_interval. Shape (3, 3)."""
    delta = 1.0 / (T * fr)
    out = np.empty((len(DEFECTS), 3))
    for c, d in enumerate(DEFECTS):
        for h in (1, 2, 3):
            lo, hi = h * orders[d] * (1 - s_max) - delta, h * orders[d] * (1 + eps) + delta
            i0, i1 = np.searchsorted(f, [lo * fr, hi * fr])
            out[c, h - 1] = np.clip(L[i0:max(i1, i0 + 1)].max(), *clip)
    return out


def peak_offset(f: np.ndarray, L: np.ndarray, fr: float, centre_order: float, tol: float = 0.03) -> float:
    """Relative offset (%) of the largest L within +/-tol of centre_order from centre_order."""
    i0, i1 = np.searchsorted(f, [centre_order * (1 - tol) * fr, centre_order * (1 + tol) * fr])
    i = i0 + int(np.argmax(L[i0:i1]))
    return 100 * (f[i] / fr - centre_order) / centre_order
