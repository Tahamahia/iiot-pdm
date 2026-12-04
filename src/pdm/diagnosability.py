"""Diagnosability of a bearing defect by envelope analysis on a given machine.

A localized defect of kind d (BPFI, BPFO, 2BSF) gives envelope-spectrum lines at h * f_d,
f_d = o_d * f_r, where o_d is the defect order (pdm.bearing) and f_r the shaft frequency. Other
periodic sources also leave lines in the envelope spectrum ("interferers"):

  * integer shaft orders k * f_r   (unbalance, misalignment, coupling, anything that repeats once
                                    per revolution: the machine itself);
  * fixed lines in Hz               (e.g. 100 Hz from a 50 Hz supply, independent of speed);
  * multiples of the electrical     (m * f_e; for a synchronous motor f_e = p * f_r with p pole
    frequency f_e                    pairs, so these may coincide with shaft orders).

All quantities here are in **shaft orders** (frequency / f_r), so a fixed Hz line f becomes the
order f / f_r, which moves with speed.

Two questions are answered per channel d and harmonic h:

1. Where is the nearest interferer to the tooth centre h * o_d?  Its offset is reported
   relative to the centre, (o_i - h*o_d) / (h*o_d) in %, and in spectral bins of the analysed
   record, (o_i - h*o_d) * f_r * T (one bin = Delta f = 1/T Hz).

2. Is the tooth separable from every interferer?  The defect line is expected within

       [ h*o_d*(1 - s_max) - Delta ,  h*o_d*(1 + eps) + Delta ]      (orders)

   s_max  largest slip of the rolling elements (they lag the kinematic value, so the defect
          frequency is lower, never higher, than h*o_d by up to s_max);
   eps    small upward tolerance (speed-measurement and geometry error);
   Delta  = Delta f / f_r = 1/(T f_r), one frequency bin of a record of length T in orders
          (a line leaks over about one bin on either side).
   The tooth is separable if no interferer falls inside this interval: an envelope peak inside
   it can then only come from the defect.

comb_windows() returns the windows that the fixed DAES comb rule (pdm.daes_rule.comb) actually
searches: cells harmonic_index(h) +/- (1+h) of the u = f/f_d grid, converted to shaft orders.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bearing import BearingGeometry
from .dsp.daes import DEFECTS, harmonic_index


def comb_windows(bearing: BearingGeometry, n_harm: int = 3, ppu: int = 32, u_min: float = 0.25) -> dict:
    """Windows searched by pdm.daes_rule.comb, per channel and harmonic.

    Cell i of the DAES grid covers u in [u_min + i/ppu, u_min + (i+1)/ppu). The comb rule takes
    the max over cells c-w .. c+w with c = harmonic_index(h), w = 1+h, i.e. the u interval
    [u_min + (c-w)/ppu, u_min + (c+w+1)/ppu). Multiplying by the defect order o_d gives the
    window in shaft orders. rel_lo / rel_hi are the window edges relative to the tooth centre h
    (u/h - 1, in %).

    Returns {channel: [ {h, u_lo, u_hi, lo, hi, rel_lo_pct, rel_hi_pct}, ... ]}."""
    orders = bearing.fault_orders()
    out = {}
    for d in DEFECTS:
        rows = []
        for h in range(1, n_harm + 1):
            c, w = harmonic_index(h, ppu=ppu, u_min=u_min), 1 + h
            u_lo, u_hi = u_min + (c - w) / ppu, u_min + (c + w + 1) / ppu
            rows.append({"h": h, "u_lo": u_lo, "u_hi": u_hi, "lo": u_lo * orders[d], "hi": u_hi * orders[d],
                         "rel_lo_pct": 100 * (u_lo / h - 1), "rel_hi_pct": 100 * (u_hi / h - 1)})
        out[d] = rows
    return out


@dataclass
class Interferers:
    """Families of interfering envelope lines.

    max_order      integer shaft orders k = 1 .. max_order are included (0 disables them);
    fixed_hz       lines fixed in Hz (independent of speed);
    fe_hz          electrical frequency (None: no electrical family); its multiples m*f_e,
                   m = 1 .. fe_multiples, are included."""
    max_order: int = 30
    fixed_hz: tuple = ()
    fe_hz: float | None = None
    fe_multiples: int = 6
    extra: list = field(default_factory=list)   # [(label, order)] lines given directly in orders

    def lines(self, fr_hz: float) -> list[tuple[str, float]]:
        """All interferer lines as (label, order) at shaft frequency fr_hz."""
        out = [(f"{k}x", float(k)) for k in range(1, self.max_order + 1)]
        out += [(f"{f:g} Hz", f / fr_hz) for f in self.fixed_hz]
        if self.fe_hz:
            out += [(f"{m} fe", m * self.fe_hz / fr_hz) for m in range(1, self.fe_multiples + 1)]
        return out + [(str(l), float(o)) for l, o in self.extra]


def tooth_interval(order_d: float, h: int, s_max: float, eps: float, T: float, fr_hz: float) -> tuple[float, float]:
    """Interval (orders) in which the h-th defect line is expected: [h o (1-s_max) - D, h o (1+eps) + D],
    D = 1/(T fr) is one frequency bin of a T-second record, in orders."""
    delta = 1.0 / (T * fr_hz)
    c = h * order_d
    return c * (1 - s_max) - delta, c * (1 + eps) + delta


def assess(bearing: BearingGeometry, rpm: float, T: float, s_max: float, eps: float,
           interferers: Interferers | None = None, n_harm: int = 3) -> list[dict]:
    """Per channel d and harmonic h: nearest interferer (label, order, offset in % of the tooth
    centre and in bins of a T-second record), the tooth interval, whether the tooth is
    separable (no interferer inside it), and the interferers that fall inside the DAES comb
    window of that tooth (they raise the comb evidence of the channel)."""
    interferers = interferers or Interferers()
    fr = rpm / 60.0
    lines = interferers.lines(fr)
    orders = bearing.fault_orders()
    win = comb_windows(bearing, n_harm)
    out = []
    for d in DEFECTS:
        for h in range(1, n_harm + 1):
            c = h * orders[d]
            lab, o = min(lines, key=lambda l: abs(l[1] - c))
            lo, hi = tooth_interval(orders[d], h, s_max, eps, T, fr)
            w = win[d][h - 1]
            out.append({
                "channel": d, "h": h, "centre_order": c,
                "nearest": lab, "nearest_order": o,
                "offset_pct": 100 * (o - c) / c, "offset_bins": (o - c) * fr * T,
                "tooth_lo": lo, "tooth_hi": hi,
                "separable": not any(lo <= x <= hi for _, x in lines),
                "in_tooth": [l for l, x in lines if lo <= x <= hi],
                "in_comb_window": [l for l, x in lines if w["lo"] <= x < w["hi"]],
            })
    return out


def nearest_integer_offset(order: float) -> tuple[int, float]:
    """Nearest integer shaft order k to `order` and its offset (k - order)/order in %."""
    k = int(np.rint(order))
    return k, 100 * (k - order) / order
