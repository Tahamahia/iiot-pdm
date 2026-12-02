"""Train/test protocols on the CWRU 12 kHz drive-end data.

Two protocols are implemented:

1. ``wdcnn``: the protocol of Zhang et al. (2017), the base paper. Ten classes
   (healthy + 3 fault types x 3 fault sizes), datasets A/B/C = motor load 1/2/3 hp,
   D = A u B u C. 660 overlapping training windows and 25 non-overlapping test
   windows of 2048 points per class and load. Training and test windows come from
   the *same recording*, which is the leakage that later work criticises.

2. ``fault_size``: the leakage-free protocol of Hendriks et al. (2022). Classes are
   the fault *type* only (healthy, inner race, outer race, ball). Datasets are
   grouped by fault size (0.007 / 0.014 / 0.021 in), so training and testing use
   different physical bearing specimens. The single healthy bearing cannot be
   split by specimen; its recording is split in time instead.

In both protocols the healthy baseline, which CWRU only provides at 48 kHz, is
resampled to 12 kHz with an anti-aliasing filter. Feeding it at 48 kHz (as is
sometimes done) would give the network a sampling-rate shortcut to the healthy
class.

Within every recording, the first part supplies training windows and the last
part supplies test windows, so no sample is ever shared between the two.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .cwru import load_record

L_WIN = 2048
LOADS_WDCNN = {"A": 1, "B": 2, "C": 3}
SIZES = ("007", "014", "021")
CLASSES_10 = ["Normal"] + [f"{t}{s}" for t in ("B", "IR") for s in SIZES] + [f"OR{s}@6" for s in SIZES]
CLASSES_4 = ["Normal", "IR", "OR", "B"]


@dataclass
class Split:
    x: np.ndarray          # (n, 2048) float32
    y: np.ndarray          # (n,) int64
    rpm: np.ndarray        # (n,) shaft speed per window (from the record's tachometer value)
    classes: list[str]


def _file_for(cls: str, load: int) -> str:
    return f"Normal/Normal_{load}.mat" if cls == "Normal" else f"12k_DE/{cls}_{load}.mat"


@lru_cache(maxsize=None)
def _signal(root: str, cls: str, load: int) -> tuple[np.ndarray, float]:
    rec = load_record(Path(root, _file_for(cls, load)), target_fs=12_000)
    return rec.signal.astype(np.float32), rec.rpm


def _windows(x: np.ndarray, n_train: int, n_test: int, L: int = L_WIN,
             test_fraction: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Test windows: non-overlapping, taken from the end of the record.
    Training windows: evenly spaced (overlapping) over the remaining start."""
    test_len = n_test * L if test_fraction is None else int(len(x) * test_fraction)
    n_test_eff = min(n_test, test_len // L)
    split = len(x) - test_len
    xtr, xte = x[:split], x[split:]
    starts = np.linspace(0, len(xtr) - L, n_train).astype(int)
    train = np.stack([xtr[s:s + L] for s in starts])
    test = np.stack([xte[i * L:(i + 1) * L] for i in range(n_test_eff)])
    return train, test


def wdcnn_dataset(root: str, loads: list[int], n_train: int = 660, n_test: int = 25) -> tuple[Split, Split]:
    xs_tr, ys_tr, r_tr, xs_te, ys_te, r_te = [], [], [], [], [], []
    for load in loads:
        for ci, cls in enumerate(CLASSES_10):
            x, rpm = _signal(root, cls, load)
            tr, te = _windows(x, n_train, n_test)
            xs_tr.append(tr); ys_tr += [ci] * len(tr); r_tr += [rpm] * len(tr)
            xs_te.append(te); ys_te += [ci] * len(te); r_te += [rpm] * len(te)
    mk = lambda xs, ys, rs: Split(np.concatenate(xs), np.array(ys), np.array(rs, np.float32), CLASSES_10)
    return mk(xs_tr, ys_tr, r_tr), mk(xs_te, ys_te, r_te)


def fault_size_dataset(root: str, size: str, loads=(1, 2, 3), n_per_record: int = 220,
                       part: str = "train") -> Split:
    """All windows of one fault size (all three fault types, all loads) plus healthy windows.

    ``part`` selects which time segment of the *healthy* recording is used
    ("train" = first 60 %, "test" = last 40 %), so healthy windows never overlap
    between a training set and a test set. Faulty recordings are used whole:
    they belong to a different bearing specimen than any other fault size.
    """
    xs, ys, rs = [], [], []
    for load in loads:
        for ci, cls in enumerate(CLASSES_4):
            name = "Normal" if cls == "Normal" else (f"OR{size}@6" if cls == "OR" else f"{cls}{size}")
            x, rpm = _signal(root, name, load)
            if cls == "Normal":
                cut = int(0.6 * len(x))
                x = x[:cut] if part == "train" else x[cut:]
            starts = np.linspace(0, len(x) - L_WIN, n_per_record).astype(int)
            xs.append(np.stack([x[s:s + L_WIN] for s in starts]))
            ys += [ci] * n_per_record
            rs += [rpm] * n_per_record
    return Split(np.concatenate(xs), np.array(ys), np.array(rs, np.float32), CLASSES_4)


def add_awgn(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add white Gaussian noise so that 10*log10(P_signal / P_noise) = snr_db, per window."""
    p_sig = np.mean(x.astype(np.float64) ** 2, axis=1, keepdims=True)
    p_noise = p_sig / 10 ** (snr_db / 10)
    return (x + rng.standard_normal(x.shape) * np.sqrt(p_noise)).astype(np.float32)
