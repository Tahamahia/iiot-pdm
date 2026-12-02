"""Loader for the Case Western Reserve University (CWRU) bearing dataset.

Expected folder layout (as in the public mirror github.com/XiongMeijing/CWRU-1):

    <root>/12k_DE/IR007_1.mat      inner-race fault, 0.007 in, motor load 1 hp
    <root>/12k_DE/OR021@6_3.mat    outer-race fault at 6 o'clock, 0.021 in, 3 hp
    <root>/12k_DE/B014_2.mat       ball fault, 0.014 in, 2 hp
    <root>/48k_DE/...              same naming, sampled at 48 kHz
    <root>/Normal/Normal_0.mat     healthy baseline (sampled at 48 kHz)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

import numpy as np
import scipy.io
from scipy.signal import resample_poly

# Nominal motor speed for each load level (CWRU Bearing Data Center)
NOMINAL_RPM = {0: 1797.0, 1: 1772.0, 2: 1750.0, 3: 1730.0}

FS_BY_FOLDER = {"12k_DE": 12_000, "12k_FE": 12_000, "48k_DE": 48_000, "Normal": 48_000}

_NAME_RE = re.compile(
    r"^(?P<fault>IR|OR|B|Normal)(?P<size>\d{3})?(?:@(?P<pos>\d+))?_(?P<load>\d)$"
)

FAULT_NAMES = {"IR": "Inner race", "OR": "Outer race", "B": "Ball", "Normal": "Normal"}


@dataclass
class CWRURecord:
    path: Path
    fault: str            # "IR" | "OR" | "B" | "Normal"
    size_in: float        # defect diameter in inches (0 for Normal)
    position: str | None  # outer-race defect clock position ("3", "6", "12")
    load_hp: int
    fs: int
    signal: np.ndarray = field(repr=False)
    rpm: float

    @property
    def label(self) -> str:
        if self.fault == "Normal":
            return f"Normal_{self.load_hp}"
        pos = f"@{self.position}" if self.position else ""
        return f"{self.fault}{int(round(self.size_in * 1000)):03d}{pos}_{self.load_hp}"


def parse_name(stem: str) -> dict:
    m = _NAME_RE.match(stem)
    if not m:
        raise ValueError(f"Unrecognised CWRU file name: {stem}")
    return {
        "fault": m["fault"],
        "size_in": int(m["size"]) / 1000 if m["size"] else 0.0,
        "position": m["pos"],
        "load_hp": int(m["load"]),
    }


def _pick_channel(mat: dict, channel: str) -> tuple[np.ndarray, float | None]:
    """Return the requested accelerometer channel and the recorded RPM if present.

    Some original CWRU files contain variables from more than one recording
    (e.g. X098_* and X099_*). We take the channel whose record number appears
    most often in the file, which is the record the file is named after.
    """
    keys = [k for k in mat if k.endswith(f"_{channel}_time")]
    if not keys:
        raise KeyError(f"No {channel} channel in file")
    rec_ids = [k.split("_")[0] for k in mat if not k.startswith("__")]
    best = max(keys, key=lambda k: rec_ids.count(k.split("_")[0]))
    rec = best.split("_")[0]
    rpm_key = f"{rec}RPM"
    rpm = float(np.squeeze(mat[rpm_key])) if rpm_key in mat else None
    return np.asarray(mat[best], dtype=np.float64).ravel(), rpm


def load_record(path: str | Path, channel: str = "DE", target_fs: int | None = None) -> CWRURecord:
    path = Path(path)
    meta = parse_name(path.stem)
    fs = FS_BY_FOLDER.get(path.parent.name, 12_000)
    x, rpm = _pick_channel(scipy.io.loadmat(path), channel)
    if rpm is None or not 1500 < rpm < 1900:
        rpm = NOMINAL_RPM[meta["load_hp"]]
    if target_fs and target_fs != fs:
        g = np.gcd(target_fs, fs)
        x = resample_poly(x, target_fs // g, fs // g)  # anti-aliased rational resampling
        fs = target_fs
    return CWRURecord(path=path, fs=fs, signal=x, rpm=rpm, **meta)


def list_records(root: str | Path, folder: str) -> list[Path]:
    return sorted(Path(root, folder).glob("*.mat"))
