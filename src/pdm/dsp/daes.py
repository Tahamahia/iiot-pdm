"""Defect-aligned envelope spectrum (DAES): a bearing-agnostic input representation.

A localized defect produces impacts at a rate f_d (BPFO, BPFI or 2xBSF) that depends on
the bearing geometry and the shaft speed. The squared envelope spectrum (SES) of the
vibration therefore shows peaks at h * f_d, h = 1, 2, 3, ...

DAES resamples the SES onto a normalised axis

    u = f / f_d            (one axis per candidate defect d)

so that, for *any* bearing, speed or sampling rate, the evidence of defect d always sits
at u = 1, 2, 3, ... in channel d. A model that reads DAES sees the same picture for a
6205 bearing at 1750 rpm sampled at 12 kHz and for a 6203 bearing at 900 rpm sampled at
64 kHz; only the (known) bearing geometry and speed are needed to build it.

Pipeline for one window x (fs, rpm, geometry):
  1. cepstral pre-whitening  x_w = IFFT(X / |X|)        removes tones and transfer-path colour
  2. squared envelope        e2  = |x_w + j H{x_w}|^2   instantaneous energy of the impacts
  3. spectrum                S(f) = |FFT(hann * (e2 - mean))|, zero-padded (interpolation only)
  4. level normalisation     L(f) = log( S(f) / median(S over 0.5..25 shaft orders) )
                             -> dimensionless: 0 = typical background, >0 = a peak above it
  5. defect alignment        DAES[d, k] = max of L(f) over the cell u_k +/- du/2, f = u * f_d
                             (max-pooling resampling, so a sharp peak is never skipped)
"""
from __future__ import annotations

import numpy as np
from scipy.signal import hilbert

from ..bearing import BearingGeometry

# channel order matches the fault classes "IR", "OR", "B" of protocols.CLASSES_4[1:]
DEFECTS = ("BPFI", "BPFO", "2BSF")


def _ses(x: np.ndarray, fs: float, nfft: int) -> tuple[np.ndarray, np.ndarray]:
    x = x - x.mean()
    X = np.fft.rfft(x)
    xw = np.fft.irfft(X / (np.abs(X) + 1e-12), n=len(x))
    e2 = np.abs(hilbert(xw)) ** 2
    e2 = (e2 - e2.mean()) * np.hanning(len(e2))
    return np.fft.rfftfreq(nfft, 1.0 / fs), np.abs(np.fft.rfft(e2, nfft))


def grid(n_harm: int = 4, ppu: int = 32, u_min: float = 0.25) -> np.ndarray:
    """Cell edges on the normalised axis u: from u_min to n_harm + 0.5, ppu cells per unit."""
    n_cells = int(round((n_harm + 0.5 - u_min) * ppu))
    return u_min + np.arange(n_cells + 1) / ppu


def harmonic_index(h: int, n_harm: int = 4, ppu: int = 32, u_min: float = 0.25) -> int:
    """Index of the cell that contains u = h."""
    return int(np.floor((h - u_min) * ppu))


def daes(x: np.ndarray, fs: float, rpm: float, bearing: BearingGeometry,
         n_harm: int = 4, ppu: int = 32, u_min: float = 0.25, oversample: int = 8,
         clip: tuple[float, float] = (-3.0, 8.0)) -> np.ndarray:
    """DAES of one window: array of shape (3, n_cells), channels in DEFECTS order."""
    nfft = int(2 ** np.ceil(np.log2(oversample * len(x))))
    f, S = _ses(x, fs, nfft)
    fr = rpm / 60.0
    band = (f >= 0.5 * fr) & (f <= 25.0 * fr)
    L = np.log(S / (np.median(S[band]) + 1e-12) + 1e-12)
    edges = grid(n_harm, ppu, u_min)
    orders = bearing.fault_orders()
    out = np.empty((len(DEFECTS), len(edges) - 1), np.float32)
    for c, d in enumerate(DEFECTS):
        idx = np.searchsorted(f, edges * orders[d] * fr)
        idx = np.minimum(idx, len(L) - 1)
        out[c] = np.maximum.reduceat(L, idx)[:-1]   # max of L over each cell (nearest bin if empty)
    return np.clip(out, *clip)


def daes_batch(X: np.ndarray, fs: float, rpm: np.ndarray, bearing: BearingGeometry, **kw) -> np.ndarray:
    return np.stack([daes(x, fs, float(r), bearing, **kw) for x, r in zip(X, rpm)])
