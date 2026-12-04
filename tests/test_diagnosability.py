"""Numbers of the round-3 review finding (comb windows vs integer shaft orders)."""
import numpy as np
import pytest

from pdm.bearing import PADERBORN_6203, SKF_6203, SKF_6205
from pdm.diagnosability import Interferers, assess, comb_windows, nearest_integer_offset


def test_comb_window_spans():
    w = comb_windows(PADERBORN_6203)["BPFO"]
    spans = [(r["rel_lo_pct"], r["rel_hi_pct"]) for r in w]
    np.testing.assert_allclose(spans, [(-6.25, 9.375), (-4.6875, 6.25), (-100 / 24, 100 * 0.15625 / 3)], atol=1e-9)
    assert round(w[2]["rel_lo_pct"], 2) == -4.17 and round(w[2]["rel_hi_pct"], 2) == 5.21


@pytest.mark.parametrize("bearing,expect", [
    (PADERBORN_6203, {"BPFI": 1.10, "BPFO": -1.78, "2BSF": 0.17}),
    (SKF_6203, {"BPFI": 1.07, "BPFO": -1.74, "2BSF": 0.31}),
])
def test_6203_offsets_and_every_window_holds_a_shaft_order(bearing, expect):
    o = bearing.fault_orders()
    for d, pct in expect.items():
        k, off = nearest_integer_offset(o[d])
        assert round(off, 2) == pct
        for h in (1, 2, 3):                                   # same relative offset at every h
            assert nearest_integer_offset(h * o[d])[1] == pytest.approx(off, abs=1e-9)
    for d, rows in comb_windows(bearing).items():
        for r in rows:
            assert np.floor(r["hi"]) >= np.ceil(r["lo"]), (d, r["h"])   # an integer inside


def test_6205_h1_bpfi_bpfo_hold_no_integer_order():
    o = SKF_6205.fault_orders()
    W = comb_windows(SKF_6205)
    has_int = {(d, r["h"]): np.floor(r["hi"]) >= np.ceil(r["lo"]) for d, rows in W.items() for r in rows}
    assert not has_int[("BPFI", 1)] and not has_int[("BPFO", 1)]
    assert sum(has_int.values()) == 7
    assert round(abs(nearest_integer_offset(o["BPFI"])[1]), 1) == 7.7
    assert round(abs(nearest_integer_offset(o["BPFO"])[1]), 1) == 11.6


def _windows_holding(bearing, order):
    return [(d, r["h"]) for d, rows in comb_windows(bearing).items() for r in rows if r["lo"] <= order < r["hi"]]


def test_k001_mains_lines():
    fr = 1499.6 / 60
    np.testing.assert_allclose([100 / fr, 200 / fr, 300 / fr], [4.001, 8.002, 12.003], atol=6e-4)
    assert [_windows_holding(PADERBORN_6203, f / fr) for f in (100, 200, 300)] == [[("2BSF", 1)], [("2BSF", 2)], [("2BSF", 3)]]
    fr9 = 899.8 / 60
    assert all(_windows_holding(PADERBORN_6203, f / fr9) == [] for f in (100, 200, 300))


def test_inner_race_sidebands():
    o = PADERBORN_6203.fault_orders()
    assert round(o["BPFI"] - 1, 3) == 3.946 and round(o["BPFI"] - 2, 3) == 2.946
    assert ("2BSF", 1) in _windows_holding(PADERBORN_6203, o["BPFI"] - 1)
    assert ("BPFO", 1) in _windows_holding(PADERBORN_6203, o["BPFI"] - 2)


def test_separability_paderborn_6203():
    """2BSF is never separable from 4x; BPFO (3.054 vs 3) only with small slip; BPFI with small eps."""
    r = {(x["channel"], x["h"]): x for x in assess(PADERBORN_6203, 1500, T=4.0, s_max=0.01, eps=0.005)}
    assert not any(r[("2BSF", h)]["separable"] for h in (1, 2, 3))
    assert all(r[("BPFO", h)]["separable"] for h in (1, 2, 3))
    assert all(r[("BPFI", h)]["separable"] for h in (1, 2, 3))
    r = {(x["channel"], x["h"]): x for x in assess(PADERBORN_6203, 1500, T=4.0, s_max=0.02, eps=0.005)}
    assert not r[("BPFO", 1)]["separable"] and r[("BPFO", 1)]["nearest"] == "3x"
    assert r[("BPFO", 1)]["offset_bins"] == pytest.approx((3 - 3.0543) * 25 * 4, abs=0.02)
    # a fixed 100 Hz line at 1500 rpm sits on 4x, so it is reported as an interferer of 2BSF too
    r = {(x["channel"], x["h"]): x for x in assess(PADERBORN_6203, 1499.6, T=4.0, s_max=0.01, eps=0.005,
                                                   interferers=Interferers(fixed_hz=(100.0,)))}
    assert "100 Hz" in r[("2BSF", 1)]["in_tooth"]
