"""Phase 4 field layer: codec, front end, register map, pacing, gateway checks, OPC UA nodes, lock."""
import asyncio
import socket

import numpy as np
import pytest

from pdm.field import codec, registers
from pdm.field.frontend import G, preset
from pdm.field.gateway import BlockTracker
from pdm.field.node import Pacer


# ---- codec ------------------------------------------------------------------------------------
def _block(seq, t0=1_700_000_000_000_000_000, n=1200, fs=12000.0, node=101):
    c = np.arange(n, dtype=np.int32) * (-1) ** seq
    return codec.encode(codec.BlockHeader(node, seq, t0, fs, n, 5.96e-6, 2), c), c


def test_codec_roundtrip_and_layout():
    buf, c = _block(7)
    assert len(buf) == 40 + 4 * 1200 and buf[:4] == b"PDMV"
    h, got = codec.decode(buf)
    assert (h.node_id, h.seq, h.count, h.fs, h.scale, h.unit) == (101, 7, 1200, 12000.0, 5.96e-6, 2)
    np.testing.assert_array_equal(got, c)
    assert h.t_end_ns() == h.t0_ns + 100_000_000


def test_codec_rejects_bad_blocks():
    buf, _ = _block(1)
    with pytest.raises(ValueError):
        codec.decode(b"XXXX" + buf[4:])
    with pytest.raises(ValueError):
        codec.decode(buf[:-4])
    with pytest.raises(ValueError):
        codec.encode(codec.BlockHeader(1, 0, 0, 1.0, 3, 1.0), np.zeros(2, np.int32))


# ---- front end --------------------------------------------------------------------------------
def test_frontend_scale_quantisation_and_clipping():
    fe = preset("wireless_mems_16bit_16g")
    assert fe.scale("g") == pytest.approx(16 / 32768)
    x = np.array([0.0, 1.0, -1.0, 20.0, -20.0])
    c, nclip = fe.digitise(x, "g")
    assert nclip == 2 and c[3] == 32767 and c[4] == -32768
    np.testing.assert_allclose(c[:3] * fe.scale("g"), x[:3], atol=fe.scale("g") / 2)
    fe24 = preset("wired_iepe_24bit")
    assert fe24.range_g() == pytest.approx(50.0)
    c, _ = fe24.digitise(np.array([9.80665]), "m/s^2")       # 1 g in m/s^2
    assert c[0] * fe24.scale("m/s^2") == pytest.approx(G, abs=fe24.scale("m/s^2"))


# ---- register map -----------------------------------------------------------------------------
def test_register_map_roundtrip_scaling_word_order():
    vals = {"speed": 1797.0, "load": 3.0, "motor_current": 6.8, "temperature": -5.3,
            "status": registers.status_word(True, True, False, True), "heartbeat": 70000}
    regs = registers.encode(vals)
    assert regs[0] == 17970 and regs[1] == 300 and regs[2] == 680
    assert regs[3] == (-53) & 0xFFFF                           # int16 two's complement
    assert regs[4] == 0b1011
    assert (regs[5], regs[6]) == (70000 >> 16, 70000 & 0xFFFF)  # high word first
    back = registers.decode(regs)
    for k, v in vals.items():
        assert back[k] == pytest.approx(v)
    with pytest.raises(ValueError):
        registers.encode({"speed": 7000.0})                    # 70000 > uint16


def test_m1_process_temperature_first_order():
    p = registers.M1Process()
    for _ in range(6000):                                      # 600 s at 10 Hz, tau = 60 s
        v = p.update({"rpm": 1750, "load_hp": 2}, 0.1)
    assert v["temperature"] == pytest.approx(25 + 8 * 2, abs=0.01)
    assert v["motor_current"] == pytest.approx(2.0 + 1.6 * 2)


# ---- pacing -----------------------------------------------------------------------------------
class FakeClock:
    """Monotonic clock whose n-th sleep oversleeps by over[n] seconds."""

    def __init__(self, over):
        self.t, self.n, self.over = 100.0, 0, over

    def clock(self):
        return self.t

    def sleep(self, d):
        self.t += d + self.over.get(self.n, 0.0)
        self.n += 1


def test_pacer_deadlines_do_not_drift():
    fc = FakeClock({10: 0.25})                                 # block 10 oversleeps by 2.5 blocks
    p = Pacer(0.1, clock=fc.clock, sleep=fc.sleep)
    late = [p.wait() for _ in range(1000)]
    assert p.deadline(999) == pytest.approx(100.0 + 1000 * 0.1)
    assert fc.t == pytest.approx(200.0)                        # still ends on time: no drift
    np.testing.assert_allclose([x for x in late if x > 0], [0.25, 0.15, 0.05])   # caught up in 2 blocks


# ---- gateway checks ---------------------------------------------------------------------------
def test_block_tracker_gaps_duplicates_time_errors():
    tr = BlockTracker(record=True)
    t0 = 1_700_000_000_000_000_000
    for s in (0, 1, 3, 3, 4):
        tr.add(_block(s, t0 + s * 100_000_000)[0], t0 + (s + 1) * 100_000_000 + 2_000_000, s * 0.1)
    tr.add(_block(5, t0 + 5 * 100_000_000 + 10_000_000)[0], 0, 0.5)   # 10 ms off: time error
    s = tr.summary()
    assert (s["received"], s["lost"], s["duplicates"], s["time_errors"]) == (5, 1, 1, 1)
    assert s["latency_ms_p50"] == pytest.approx(2.0)
    assert sorted(tr.blocks) == [0, 1, 3, 4, 5]


# ---- OPC UA nodes -----------------------------------------------------------------------------
def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def test_opcua_nodes_and_units():
    asyncua = pytest.importorskip("asyncua")
    from pdm.field.controllers import OPCUA_NS, OPCUA_VARS, build_opcua
    plant = {"assets": {"M2": {"controller": {"endpoint": "unused", "security": "none"}}}}
    ep = f"opc.tcp://127.0.0.1:{_free_port()}/pdm/"

    async def go():
        server, nodes = await build_opcua(plant, "M2", ep)
        async with server:
            await nodes["Speed"].write_value(1499.6)
            async with asyncua.Client(ep) as c:
                idx = await c.get_namespace_index(OPCUA_NS)
                drive = await c.nodes.objects.get_child([f"{idx}:Plant", f"{idx}:Line1", f"{idx}:M2", f"{idx}:Drive"])
                names = sorted([(await n.read_browse_name()).Name for n in await drive.get_children()])
                speed = await (await drive.get_child(f"{idx}:Speed")).read_value()
                unit = await (await drive.get_child([f"{idx}:Torque", f"{idx}:EngineeringUnit"])).read_value()
        return names, speed, unit

    names, speed, unit = asyncio.run(go())
    assert names == sorted(OPCUA_VARS) and speed == pytest.approx(1499.6) and unit == "N.m"


# ---- M2 replays dev bearings only ---------------------------------------------------------------
def test_plant_refuses_test_bearings(monkeypatch):
    from pdm.datasets.paderborn import TestSetLocked
    from pdm.field.plant import load_recording
    monkeypatch.delenv("PDM_UNLOCK_TEST", raising=False)
    asset = {"source": "paderborn", "data_root": "data/paderborn", "fs": 64000}
    with pytest.raises(TestSetLocked):
        load_recording(asset, "K004/N15_M07_F10_K004_1.npz", "vibration_1")
