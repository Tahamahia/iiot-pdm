"""Unit tests: kinematics against published CWRU values, DSP on synthetic faults."""
import numpy as np
import pytest

from pdm.bearing import SKF_6205, SKF_6203
from pdm.dsp.envelope import ses_cpw, ses_sk, select_band
from pdm.dsp.features import time_features
from pdm.diagnosis import diagnose


def test_skf6205_orders_match_cwru_table():
    # CWRU Bearing Data Center, drive-end bearing defect frequencies (x shaft speed)
    o = SKF_6205.fault_orders()
    assert o["BPFI"] == pytest.approx(5.4152, abs=2e-4)
    assert o["BPFO"] == pytest.approx(3.5848, abs=2e-4)
    assert o["FTF"] == pytest.approx(0.39828, abs=2e-4)
    assert o["2BSF"] == pytest.approx(4.7135, abs=2e-4)


def test_skf6203_orders_match_cwru_table():
    o = SKF_6203.fault_orders()
    assert o["BPFI"] == pytest.approx(4.9469, abs=2e-4)
    assert o["BPFO"] == pytest.approx(3.0530, abs=2e-4)
    # published value rounds the 4-digit dimensions slightly differently (0.007 % off)
    assert o["2BSF"] == pytest.approx(3.9874, abs=5e-4)


def synthetic_bearing(f_fault, fs=12_000, seconds=10.0, f_res=3_000.0, snr_db=-5.0, slip=0.01, seed=0):
    """Impacts at f_fault (with random slip jitter) ringing a damped resonance, plus noise."""
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    x = np.zeros(n)
    t_imp, T = 0.0, 1.0 / f_fault
    while t_imp < seconds:
        i = int(t_imp * fs)
        if i < n:
            x[i] += 1.0
        t_imp += T * (1 + slip * rng.standard_normal())
    t = np.arange(int(0.01 * fs)) / fs
    ring = np.exp(-800 * t) * np.sin(2 * np.pi * f_res * t)
    sig = np.convolve(x, ring)[:n]
    p_sig = np.mean(sig**2)
    noise = rng.standard_normal(n) * np.sqrt(p_sig / 10 ** (snr_db / 10))
    return sig + noise


@pytest.mark.parametrize("method", ["sk", "cpw"])
def test_envelope_recovers_fault_rate(method):
    fs, f_fault = 12_000, 107.3
    x = synthetic_bearing(f_fault, fs)
    f, s = (ses_sk(x, fs)[:2]) if method == "sk" else ses_cpw(x, fs)
    band = (f > 20) & (f < 400)
    f_peak = f[band][np.argmax(s[band])]
    assert f_peak == pytest.approx(f_fault, rel=0.02)


def test_sk_finds_resonance_band():
    x = synthetic_bearing(107.3, f_res=3_000.0)
    b = select_band(x, 12_000)
    assert b.f_low - 200 <= 3_000 <= b.f_high + 200


def test_diagnose_inner_race():
    fr = 1772 / 60
    ff = {k: v * fr for k, v in SKF_6205.fault_orders().items()}
    x = synthetic_bearing(ff["BPFI"], snr_db=-8)
    f, s = ses_cpw(x, 12_000)
    d = diagnose(f, s, ff, threshold_db=6.0)
    assert d.predicted == "IR"


def test_kurtosis_gaussian_vs_impulsive():
    rng = np.random.default_rng(1)
    assert time_features(rng.standard_normal(100_000))["kurtosis"] == pytest.approx(3.0, abs=0.1)
    assert time_features(synthetic_bearing(100.0, snr_db=10))["kurtosis"] > 5


def test_paderborn_6203_orders():
    from pdm.bearing import PADERBORN_6203
    o = PADERBORN_6203.fault_orders()
    expected = {"BPFO": 3.0543, "BPFI": 4.9457, "2BSF": 3.9932, "FTF": 0.3818}
    for k, v in expected.items():
        assert abs(o[k] - v) < 5e-4, (k, o[k], v)
