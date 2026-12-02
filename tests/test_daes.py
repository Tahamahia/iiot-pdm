"""DAES must place a defect's evidence at u = 1, 2, 3 for any bearing, speed and sampling rate."""
import numpy as np

from pdm.bearing import SKF_6203, SKF_6205
from pdm.dsp.daes import DEFECTS, daes, harmonic_index


def impacts(f_imp, fs, seconds, f_res, seed=0, slip=0.01, snr_db=0.0):
    """Impacts at rate f_imp (with slip jitter) exciting a damped resonance, plus white noise."""
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    x = np.zeros(n)
    t = 0.0
    while t < seconds:
        x[min(int(t * fs), n - 1)] += 1.0
        t += (1.0 / f_imp) * (1 + slip * rng.standard_normal())
    tt = np.arange(int(0.01 * fs)) / fs
    sig = np.convolve(x, np.exp(-800 * tt) * np.sin(2 * np.pi * f_res * tt))[:n]
    noise = rng.standard_normal(n) * np.sqrt(np.mean(sig**2) / 10 ** (snr_db / 10))
    return sig + noise


def window_revs(bearing, rpm, fs, defect, revs=5, f_res=3000.0, seed=0):
    f_imp = bearing.fault_frequencies(rpm)[defect]
    seconds = revs * 60.0 / rpm
    return daes(impacts(f_imp, fs, seconds, f_res, seed=seed), fs, rpm, bearing)


def peak_harmonic(D, c):
    cells = [harmonic_index(h) for h in (1, 2, 3)]
    return [D[c, k - 2:k + 3].max() for k in cells]


def test_defect_lands_in_its_own_channel():
    for c, defect in enumerate(DEFECTS):
        D = window_revs(SKF_6205, 1750, 12_000, defect)
        h1 = [D[k, harmonic_index(1) - 2:harmonic_index(1) + 3].max() for k in range(3)]
        assert int(np.argmax(h1)) == c, (defect, h1)
        assert h1[c] > 1.0                      # clearly above the median background (log = 0)


def test_alignment_is_invariant_to_bearing_speed_and_sampling_rate():
    a = window_revs(SKF_6205, 1750, 12_000, "BPFO", seed=1)     # CWRU drive end
    b = window_revs(SKF_6203, 900, 64_000, "BPFO", seed=2)      # Paderborn-like: 6203, 900 rpm, 64 kHz
    c = DEFECTS.index("BPFO")
    for D in (a, b):
        assert min(peak_harmonic(D, c)) > 1.0
        for h in (1, 2, 3):
            k, w = harmonic_index(h), 1 + h
            pos = k - w + int(np.argmax(D[c, k - w:k + w + 1]))
            assert abs(pos - k) <= 1 + (h == 3), (h, pos, k)   # same cell for both bearings


def test_healthy_noise_has_no_comb():
    rng = np.random.default_rng(3)
    D = daes(rng.standard_normal(2048), 12_000, 1750, SKF_6205)
    for c in range(3):
        assert max(peak_harmonic(D, c)) < 1.5
