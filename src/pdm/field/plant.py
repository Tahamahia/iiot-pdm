"""Plant configuration (configs/plant.yaml) and scenario replay.

A scenario is a timeline per asset: segments (condition, recording, duration) played one after
another. Sample n of the asset's stream (n = 0, 1, ... at the asset's fs) comes from the segment
that contains it; inside a segment the recording loops (index modulo its length). The stream is
therefore a pure function of n, so any block can be regenerated exactly (used to check that a
replay arrives bit-exact).

M2 replays Paderborn recordings: only bearings of the dev split are allowed
(pdm.datasets.paderborn.bearings("dev")); the locked test split is never opened.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]


def load_plant(path: str | Path = ROOT / "configs" / "plant.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


@dataclass
class Recording:
    x: np.ndarray            # vibration, float32, in the asset's unit
    fs: float
    rpm: float
    load_hp: float | None = None
    side: dict | None = None # Paderborn: {name: (signal, fs)} (speed, torque, force, temp, current)


def load_recording(asset: dict, rel: str, channel: str) -> Recording:
    root = ROOT / asset["data_root"]
    if asset["source"] == "cwru":
        from pdm.datasets.cwru import load_record
        r = load_record(root / rel, channel=channel, target_fs=asset["fs"])
        return Recording(np.asarray(r.signal, np.float32), float(asset["fs"]), float(r.rpm), float(r.load_hp))
    if asset["source"] == "paderborn":
        from pdm.datasets import paderborn as P
        bearing = Path(rel).parts[0]
        if bearing not in P.bearings("dev"):
            raise P.TestSetLocked(f"{bearing} is not a dev bearing; the plant replays dev bearings only")
        z = np.load(root / rel)
        side = {k: (z[k].astype(np.float32), float(z[f"{k}_fs"])) for k in P.SIDE_CHANNELS if k in z.files}
        return Recording(z["vibration"].astype(np.float32), float(z["fs"]), float(z["rpm"]), None, side)
    raise ValueError(asset["source"])


class Scenario:
    """Sample stream of one measurement point over the asset's timeline."""

    def __init__(self, plant: dict, asset_id: str, point: str = "DE", loop: bool = True):
        self.asset = plant["assets"][asset_id]
        self.fs = float(self.asset["fs"])
        ch = self.asset["points"][point]["channel"]
        self.segments = []
        start = 0
        cache = {}
        for seg in plant["scenario"][asset_id]:
            if seg["recording"] not in cache:
                cache[seg["recording"]] = load_recording(self.asset, seg["recording"], ch)
            n = int(round(seg["duration_s"] * self.fs))
            self.segments.append((start, start + n, seg["condition"], cache[seg["recording"]]))
            start += n
        self.n_total = start
        self.loop = loop

    def segment_at(self, n: int):
        n = n % self.n_total if self.loop else n
        for s in self.segments:
            if s[0] <= n < s[1]:
                return s
        raise IndexError(n)

    def samples(self, n0: int, count: int) -> np.ndarray:
        """Samples n0 .. n0+count-1 of the stream (float32, the asset's unit)."""
        out = np.empty(count, np.float32)
        n, i = n0, 0
        while i < count:
            s0, s1, _, rec = self.segment_at(n)
            base = n % self.n_total if self.loop else n
            k = min(count - i, s1 - base)
            idx = (base - s0 + np.arange(k)) % len(rec.x)
            out[i:i + k] = rec.x[idx]
            i += k; n += k
        return out

    def context(self, t_s: float) -> dict:
        """Process values at stream time t_s (s): condition, rpm, load and the Paderborn side channels."""
        n = int(t_s * self.fs)
        s0, _, cond, rec = self.segment_at(n)
        base = (n % self.n_total if self.loop else n) - s0
        out = {"condition": cond, "rpm": rec.rpm, "load_hp": rec.load_hp}
        if rec.side:
            tt = (base / self.fs) % (len(rec.x) / rec.fs)
            for k, (sig, fs) in rec.side.items():
                i = int(tt * fs) % len(sig)
                j = max(1, int(0.1 * fs))                  # mean over 0.1 s (one controller update)
                out[k] = float(np.mean(sig[i:i + j])) if i + j <= len(sig) else float(sig[i])
        return out
