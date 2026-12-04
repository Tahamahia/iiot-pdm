"""Binary block format of the vibration nodes (one MQTT message = one block of 0.1 s).

Header, little-endian, 40 bytes (struct "<4sBBHIqdId"):

  offset size type     field
  0      4    bytes    magic       b"PDMV"
  4      1    uint8    version     1
  5      1    uint8    unit code   physical unit of (count * scale), see UNITS
  6      2    uint16   node id
  8      4    uint32   sequence    block number since the node started, +1 per block (wraps at 2^32)
  12     8    int64    t0_ns       UTC time of the first sample, ns since 1970-01-01
  20     8    float64  fs          sampling rate, Hz
  28     4    uint32   count       number of samples in the block
  32     8    float64  scale       physical units per count
  40     4*count int32 counts      ADC output codes

The physical value of sample i is counts[i] * scale and its time is t0_ns + i * 1e9 / fs. The
time of every sample is therefore carried by the block itself; transport delay and jitter do not
change it. A receiver detects a lost or duplicated block from the sequence number and a time
discontinuity from t0_ns (pdm.field.gateway).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

MAGIC = b"PDMV"
VERSION = 1
HEADER = struct.Struct("<4sBBHIqdId")
UNITS = {0: "count", 1: "m/s^2", 2: "g"}
UNIT_CODES = {v: k for k, v in UNITS.items()}


@dataclass(frozen=True)
class BlockHeader:
    node_id: int
    seq: int
    t0_ns: int
    fs: float
    count: int
    scale: float
    unit: int = 2
    version: int = VERSION

    def t_end_ns(self) -> int:
        """UTC time just after the last sample (t0 + count / fs)."""
        return self.t0_ns + int(round(self.count * 1e9 / self.fs))


def encode(h: BlockHeader, counts: np.ndarray) -> bytes:
    c = np.ascontiguousarray(counts, dtype="<i4")
    if len(c) != h.count:
        raise ValueError(f"count {h.count} != {len(c)} samples")
    return HEADER.pack(MAGIC, h.version, h.unit, h.node_id, h.seq & 0xFFFFFFFF, h.t0_ns, h.fs, h.count, h.scale) + c.tobytes()


def decode(buf: bytes) -> tuple[BlockHeader, np.ndarray]:
    if len(buf) < HEADER.size:
        raise ValueError("block shorter than its header")
    magic, ver, unit, node, seq, t0, fs, count, scale = HEADER.unpack_from(buf)
    if magic != MAGIC:
        raise ValueError(f"bad magic {magic!r}")
    if ver != VERSION:
        raise ValueError(f"unsupported version {ver}")
    if len(buf) != HEADER.size + 4 * count:
        raise ValueError(f"payload {len(buf) - HEADER.size} bytes, header says {4 * count}")
    return BlockHeader(node, seq, t0, fs, count, scale, unit, ver), np.frombuffer(buf, "<i4", count, HEADER.size)
