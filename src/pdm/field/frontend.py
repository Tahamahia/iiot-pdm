"""Sensor front end of a vibration node: sensor sensitivity, optional noise floor, ADC.

A physical acceleration a(t) (in the unit of the source recording, g or m/s^2) becomes

  v      = sensitivity * (a + n)                      sensor output voltage (n: noise floor, RMS
                                                      noise_rms in the same unit, white Gaussian)
  counts = clip( round( v / lsb ), -2^(b-1), 2^(b-1) - 1 ),   lsb = full_scale / 2^(b-1)

i.e. a b-bit bipolar ADC with input range +/-full_scale volts; inputs beyond the range saturate
(clipping). The block carries scale = lsb / sensitivity, so counts * scale is the acceleration
again, quantised to one LSB. For a digital MEMS sensor the "voltage" is the sensor's internal
value and sensitivity = 1, full_scale = its range.

Presets:
  wired_iepe_24bit         IEPE accelerometer 100 mV/g, 24-bit ADC, +/-5 V  (range +/-50 g,
                           LSB 0.6 ug), noise floor off by default
  wireless_mems_16bit_16g  digital MEMS, +/-16 g, 16 bits (LSB 0.49 mg)
Sources in m/s^2 are converted with g = 9.80665 m/s^2 for the range.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G = 9.80665


@dataclass
class FrontEnd:
    name: str
    sensitivity_v_per_g: float
    adc_bits: int
    full_scale_v: float
    noise_rms_g: float = 0.0
    seed: int = 0

    def __post_init__(self):
        self._rng = np.random.default_rng(self.seed)

    def scale(self, unit: str = "g") -> float:
        """Physical units per count."""
        lsb = self.full_scale_v / 2 ** (self.adc_bits - 1)
        per_g = lsb / self.sensitivity_v_per_g
        return per_g * (G if unit == "m/s^2" else 1.0)

    def range_g(self) -> float:
        return self.full_scale_v / self.sensitivity_v_per_g

    def digitise(self, a: np.ndarray, unit: str = "g") -> tuple[np.ndarray, int]:
        """counts (int32) of the acceleration block a, and the number of clipped samples."""
        a_g = np.asarray(a, np.float64) / (G if unit == "m/s^2" else 1.0)
        if self.noise_rms_g > 0:
            a_g = a_g + self._rng.normal(0.0, self.noise_rms_g, a_g.shape)
        lsb = self.full_scale_v / 2 ** (self.adc_bits - 1)
        q = np.round(self.sensitivity_v_per_g * a_g / lsb)
        lo, hi = -2 ** (self.adc_bits - 1), 2 ** (self.adc_bits - 1) - 1
        n_clip = int(np.count_nonzero((q < lo) | (q > hi)))
        return np.clip(q, lo, hi).astype(np.int32), n_clip


PRESETS = {
    "wired_iepe_24bit": dict(sensitivity_v_per_g=0.1, adc_bits=24, full_scale_v=5.0),
    "wireless_mems_16bit_16g": dict(sensitivity_v_per_g=1.0, adc_bits=16, full_scale_v=16.0),
}


def preset(name: str, noise_rms_g: float = 0.0, seed: int = 0) -> FrontEnd:
    return FrontEnd(name, **PRESETS[name], noise_rms_g=noise_rms_g, seed=seed)
