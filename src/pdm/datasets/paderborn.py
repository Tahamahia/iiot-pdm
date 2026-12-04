"""Paderborn bearing data (Lessmeier et al. 2016), pre-registered dev / test split.

The split is fixed in configs/paderborn_split.json (from results/phase3/NOTES.md, written before
any Paderborn result was seen). Measurements are the .npz files written by
scripts/fetch_paderborn.py: data/paderborn/<bearing>/<condition>_<bearing>_<n>.npz with the
vibration signal, its sampling rate, the mean measured shaft speed and the condition code, and
(converter v2) the side channels speed (rev/min, 4 kHz), current (phase current 1, 64 kHz),
torque, force (4 kHz) and temp (bearing-module temperature, 1 Hz), each with its own rate.

The test split is locked: loading it raises PermissionError unless the environment variable
PDM_UNLOCK_TEST is exactly "1". It is set only for the final evaluation, run once, on the
project owner's explicit instruction; development work never sets it.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SPLIT_JSON = Path(__file__).resolve().parents[3] / "configs" / "paderborn_split.json"
# class indices as in protocols.CLASSES_4 (Normal, IR, OR, B); Paderborn has no ball faults here
LABELS = {"healthy": 0, "inner": 1, "outer": 2}


class TestSetLocked(PermissionError):
    pass


def split_config(path: Path | str = SPLIT_JSON) -> dict:
    return json.loads(Path(path).read_text())


def _check_unlocked(part: str) -> None:
    if part == "test" and os.environ.get("PDM_UNLOCK_TEST") != "1":
        raise TestSetLocked("the Paderborn test split is locked; it is opened only for the final run, "
                            "on explicit instruction, with PDM_UNLOCK_TEST=1")


def bearings(part: str, path: Path | str = SPLIT_JSON) -> dict[str, int]:
    """{bearing code: class index} of one part ("dev" or "test")."""
    if part not in ("dev", "test"):
        raise ValueError(f"part must be 'dev' or 'test', got {part!r}")
    _check_unlocked(part)
    cfg = split_config(path)
    return {b: LABELS[cls] for cls, codes in cfg[part].items() for b in codes}


@dataclass
class Measurement:
    bearing: str
    label: int            # 0 healthy, 1 inner race, 2 outer race
    condition: str        # e.g. N15_M07_F10
    index: int            # measurement number 1..20 within the condition
    x: np.ndarray         # vibration, float32
    fs: float             # Hz
    rpm: float            # mean measured shaft speed
    side: dict = field(default_factory=dict)   # {name: (signal float32, fs)}, only if load(side=...)


SIDE_CHANNELS = ("speed", "current", "torque", "force", "temp")


def load(part: str, root: Path | str = "data/paderborn", conditions: list[str] | None = None,
         bearings_only: list[str] | None = None, path: Path | str = SPLIT_JSON,
         side: tuple | bool = ()) -> list[Measurement]:
    """All measurements of one split part, sorted by bearing, condition and measurement number.
    The lock is checked before any file is opened. side: names from SIDE_CHANNELS to load as
    well (True: all); a file converted before v2 raises KeyError for them."""
    codes = bearings(part, path)
    cfg = split_config(path)
    conds = conditions or list(cfg["conditions"])
    out = []
    for b, label in codes.items():
        if bearings_only and b not in bearings_only:
            continue
        for f in sorted(Path(root, b).glob("*.npz")):
            cond = "_".join(f.stem.split("_")[:3])
            if cond not in conds:
                continue
            z = np.load(f)
            names = SIDE_CHANNELS if side is True else (side or ())
            extra = {k: (z[k].astype(np.float32), float(z[f"{k}_fs"])) for k in names}
            out.append(Measurement(b, label, cond, int(f.stem.rsplit("_", 1)[1]),
                                   z["vibration"].astype(np.float32), float(z["fs"]), float(z["rpm"]), extra))
    out.sort(key=lambda m: (m.bearing, conds.index(m.condition), m.index))
    return out
