"""Modbus TCP register map of the M1 controller (holding registers, function code 3).

All values are unsigned 16-bit registers unless stated; 32-bit values use two registers in
big-endian word order (high word at the lower address, "ABCD"), the usual Modbus convention.
Physical value = raw / scale.

  addr  tag              type    scale  unit   source
  0     speed            uint16  10     rpm    recording's shaft speed (CWRU: nominal rpm of the record)
  1     load             uint16  100    hp     recording's motor load (CWRU: 0-3 hp)
  2     motor_current    uint16  100    A      simulated: I = I0 + k * load (CWRU has no current channel)
  3     temperature      int16   10     degC   simulated: first-order rise towards T_amb + c * load
  4     status           uint16  1      -      bit 0 running, bit 1 replay active, bit 2 overtemperature
                                                (> 80 degC), bit 3 speed outside 1000-2000 rpm
  5-6   heartbeat        uint32  1      -      +1 per controller update (10 Hz)

The bearing condition of the scenario is NOT exposed: a drive controller does not know it.
"""
from __future__ import annotations

from dataclasses import dataclass

N_REGISTERS = 7


@dataclass(frozen=True)
class Reg:
    addr: int
    tag: str
    kind: str      # "uint16", "int16", "uint32"
    scale: float
    unit: str


REGISTER_MAP = [
    Reg(0, "speed", "uint16", 10, "rpm"),
    Reg(1, "load", "uint16", 100, "hp"),
    Reg(2, "motor_current", "uint16", 100, "A"),
    Reg(3, "temperature", "int16", 10, "degC"),
    Reg(4, "status", "uint16", 1, ""),
    Reg(5, "heartbeat", "uint32", 1, ""),
]
STATUS_BITS = {"running": 0, "replay": 1, "overtemperature": 2, "speed_out_of_range": 3}


def encode(values: dict) -> list[int]:
    """Physical values {tag: value} -> list of N_REGISTERS raw 16-bit registers."""
    regs = [0] * N_REGISTERS
    for r in REGISTER_MAP:
        raw = int(round(values.get(r.tag, 0) * r.scale))
        if r.kind == "uint16":
            if not 0 <= raw <= 0xFFFF:
                raise ValueError(f"{r.tag}={values.get(r.tag)} out of uint16 range")
            regs[r.addr] = raw
        elif r.kind == "int16":
            if not -0x8000 <= raw <= 0x7FFF:
                raise ValueError(f"{r.tag} out of int16 range")
            regs[r.addr] = raw & 0xFFFF
        else:
            raw &= 0xFFFFFFFF
            regs[r.addr], regs[r.addr + 1] = raw >> 16, raw & 0xFFFF
    return regs


def decode(regs: list[int]) -> dict:
    """Raw registers -> {tag: physical value}."""
    out = {}
    for r in REGISTER_MAP:
        if r.kind == "uint16":
            raw = regs[r.addr]
        elif r.kind == "int16":
            raw = regs[r.addr] - 0x10000 if regs[r.addr] & 0x8000 else regs[r.addr]
        else:
            raw = (regs[r.addr] << 16) | regs[r.addr + 1]
        out[r.tag] = raw / r.scale
    return out


def status_word(running=True, replay=True, overtemperature=False, speed_out_of_range=False) -> int:
    flags = dict(running=running, replay=replay, overtemperature=overtemperature, speed_out_of_range=speed_out_of_range)
    return sum(1 << STATUS_BITS[k] for k, v in flags.items() if v)


class M1Process:
    """Simulated drive quantities of M1 from the scenario context (speed and load from the recording)."""

    I0, K_I = 2.0, 1.6            # A, A per hp (no-load current + load-proportional part)
    T_AMB, K_T, TAU = 25.0, 8.0, 60.0   # degC, degC per hp, s (first-order thermal time constant)

    def __init__(self):
        self.temp = self.T_AMB
        self.heartbeat = 0

    def update(self, ctx: dict, dt: float) -> dict:
        load = float(ctx.get("load_hp") or 0.0)
        target = self.T_AMB + self.K_T * load
        self.temp += (target - self.temp) * min(1.0, dt / self.TAU)
        self.heartbeat += 1
        rpm = float(ctx["rpm"])
        return {"speed": rpm, "load": load, "motor_current": self.I0 + self.K_I * load, "temperature": self.temp,
                "status": status_word(True, True, self.temp > 80.0, not 1000 <= rpm <= 2000),
                "heartbeat": self.heartbeat}
