"""Rolling-element bearing kinematics.

Computes the characteristic defect frequencies of a rolling-element bearing
from its geometry and shaft speed. Impacts caused by a localized defect repeat
at these rates, so they are the frequencies we search for in the envelope
spectrum.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class BearingGeometry:
    """Bearing geometry (any consistent length unit)."""

    name: str
    n_balls: int
    ball_diameter: float     # d
    pitch_diameter: float    # D
    contact_angle_deg: float = 0.0  # phi

    @property
    def _ratio(self) -> float:
        """(d/D)·cos(phi): the geometric ratio that appears in every formula."""
        return self.ball_diameter / self.pitch_diameter * math.cos(
            math.radians(self.contact_angle_deg)
        )

    def fault_orders(self) -> dict[str, float]:
        """Defect frequencies as multiples of shaft speed (orders).

        FTF  = 1/2 (1 - d/D cos phi)              cage (fundamental train) rate
        BPFO = N/2 (1 - d/D cos phi)              impacts/rev on an outer-race defect
        BPFI = N/2 (1 + d/D cos phi)              impacts/rev on an inner-race defect
        BSF  = D/(2d) (1 - (d/D cos phi)^2)       ball spin rate about its own axis
        2BSF = 2 x BSF                            a ball defect strikes both races per spin
        """
        r = self._ratio
        n = self.n_balls
        bsf = self.pitch_diameter / (2 * self.ball_diameter) * (1 - r**2)
        return {
            "FTF": 0.5 * (1 - r),
            "BPFO": n / 2 * (1 - r),
            "BPFI": n / 2 * (1 + r),
            "BSF": bsf,
            "2BSF": 2 * bsf,
        }

    def fault_frequencies(self, rpm: float) -> dict[str, float]:
        """Defect frequencies in Hz for a given shaft speed in rev/min."""
        fr = rpm / 60.0
        out = {k: v * fr for k, v in self.fault_orders().items()}
        out["fr"] = fr
        return out


# CWRU test rig bearings (dimensions in inches, from the CWRU Bearing Data Center)
SKF_6205 = BearingGeometry("SKF 6205-2RS JEM (drive end)", 9, 0.3126, 1.537)
SKF_6203 = BearingGeometry("SKF 6203-2RS JEM (fan end)", 8, 0.2656, 1.122)
# Paderborn test rig bearing (Lessmeier et al. 2016; dimensions in mm): 6203, 8 balls,
# ball diameter 6.75 mm, pitch diameter 28.55 mm, contact angle 0 (results/phase3/NOTES.md)
PADERBORN_6203 = BearingGeometry("6203 (Paderborn rig)", 8, 6.75, 28.55)
