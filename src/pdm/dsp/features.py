"""Time-domain condition indicators for vibration signals."""
from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis as _kurtosis, skew as _skew


def time_features(x: np.ndarray) -> dict[str, float]:
    """Standard condition indicators of one vibration window.

    rms        sqrt(mean(x^2))             overall vibration energy
    peak       max|x|                      largest instantaneous amplitude
    crest      peak / rms                  how much the peaks stand above the energy level
    kurtosis   E[(x-mu)^4] / sigma^4       impulsiveness; ~3 for Gaussian (healthy) vibration
    skewness   E[(x-mu)^3] / sigma^3       asymmetry of the amplitude distribution
    shape      rms / mean|x|               waveform shape factor
    impulse    peak / mean|x|              impulse factor
    """
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    rms = float(np.sqrt(np.mean(x**2)))
    peak = float(np.max(np.abs(x)))
    mean_abs = float(np.mean(np.abs(x)))
    return {
        "rms": rms,
        "peak": peak,
        "crest": peak / rms,
        "kurtosis": float(_kurtosis(x, fisher=False)),
        "skewness": float(_skew(x)),
        "shape": rms / mean_abs,
        "impulse": peak / mean_abs,
    }
