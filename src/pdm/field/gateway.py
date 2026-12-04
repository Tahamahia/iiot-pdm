"""Edge gateway: ingest vibration blocks and controller values, check them, publish to the UNS.

Vibration (MQTT, <uns_root>/+/+/vib/raw[/#], QoS 1). Per node (BlockTracker):
  * duplicate   a sequence number already received (QoS 1 may deliver twice): dropped;
  * lost        sequence numbers skipped between consecutive blocks;
  * time error  t0_ns differs by more than one sample period from the time predicted by the first
                block: t0_first + (seq - seq_first) * count / fs;
  * latency     receive time (UTC) - end time of the block's last sample (t0 + count / fs);
  * jitter      |inter-arrival time - block duration| of consecutive blocks (monotonic clock).
Controllers:
  * M1 Modbus TCP: holding registers polled at the controller's update rate, decoded with
    pdm.field.registers, each tag republished as JSON on <uns_root>/M1/drive/<tag>;
  * M2 OPC UA: subscription to Plant/Line1/M2/Drive/*, republished on <uns_root>/M2/drive/<Name>.
  JSON: {"value", "unit", "timestamp" (ISO 8601 UTC), "quality": good | bad | uncertain}.

Usage:  python -m pdm.field.gateway [--duration 0] [--out results/phase4/gateway] [--record]
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import threading
import time
from pathlib import Path

import numpy as np

from .codec import decode
from .plant import load_plant
from .registers import N_REGISTERS, REGISTER_MAP
from .registers import decode as decode_regs


def iso(ns: int) -> str:
    return dt.datetime.fromtimestamp(ns / 1e9, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class BlockTracker:
    def __init__(self, record: bool = False):
        self.seen: set[int] = set()
        self.first = None          # (seq, t0_ns, count, fs)
        self.last_seq = None
        self.received = self.lost = self.dup = self.time_err = 0
        self.latency_ms: list[float] = []
        self.arrival_mono: list[float] = []
        self.samples = 0
        self.record = record
        self.blocks: dict[int, np.ndarray] = {}

    def add(self, payload: bytes, recv_ns: int, recv_mono: float) -> str:
        h, counts = decode(payload)
        if h.seq in self.seen:
            self.dup += 1
            return "duplicate"
        self.seen.add(h.seq)
        if self.first is None:
            self.first = (h.seq, h.t0_ns, h.count, h.fs)
        else:
            s0, t0, c0, fs0 = self.first
            expect = t0 + round((h.seq - s0) * c0 * 1e9 / fs0)
            if abs(h.t0_ns - expect) > 1e9 / h.fs:
                self.time_err += 1
        if self.last_seq is not None and h.seq > self.last_seq + 1:
            self.lost += h.seq - self.last_seq - 1
        self.last_seq = h.seq if self.last_seq is None else max(self.last_seq, h.seq)
        self.received += 1
        self.samples += h.count
        self.latency_ms.append((recv_ns - h.t_end_ns()) / 1e6)
        self.arrival_mono.append(recv_mono)
        if self.record:
            self.blocks[h.seq] = counts.copy()
        self.block_s = h.count / h.fs
        return "ok"

    def summary(self) -> dict:
        lat = np.array(self.latency_ms)
        out = {"received": self.received, "lost": self.lost, "duplicates": self.dup, "time_errors": self.time_err,
               "samples": self.samples}
        if len(lat):
            out.update({f"latency_ms_p{p}": float(np.percentile(lat, p)) for p in (50, 95, 99)})
            out["latency_ms_max"] = float(lat.max())
        if len(self.arrival_mono) > 2:
            ia = np.diff(self.arrival_mono)
            jit = np.abs(ia - self.block_s) * 1e3
            out.update({f"jitter_ms_p{p}": float(np.percentile(jit, p)) for p in (50, 95, 99)})
            # effective sample rate seen at the gateway: slope of arrival time vs samples delivered
            # (least squares over all blocks, so the latency of single blocks does not bias it)
            n = np.cumsum([self.first[2]] * len(self.arrival_mono))
            slope = np.polyfit(n, np.array(self.arrival_mono) - self.arrival_mono[0], 1)[0]
            out["effective_rate_ppm_arrival"] = float((1 / slope / self.first[3] - 1) * 1e6)
        return out


class Gateway:
    def __init__(self, plant: dict, record: bool = False, log_path: str | None = None):
        self.plant = plant
        self.root = plant["uns_root"]
        self.trackers: dict[str, BlockTracker] = {}
        self.record = record
        self.lock = threading.Lock()
        self.log = open(log_path, "w") if log_path else None
        self.ctx_count = {"modbus_ok": 0, "modbus_bad": 0, "opcua_updates": 0, "opcua_errors": 0}
        from .node import mqtt_client
        self.cli = mqtt_client(plant, f"gateway-{os.getpid()}")
        self.cli.on_message = self._on_message
        self.cli.subscribe(f"{self.root}/+/+/vib/raw/#", qos=1)

    def _on_message(self, client, userdata, msg):
        recv_ns, recv_mono = time.time_ns(), time.monotonic()
        with self.lock:
            tr = self.trackers.setdefault(msg.topic, BlockTracker(self.record))
            status = tr.add(msg.payload, recv_ns, recv_mono)
            if self.log:
                self.log.write(json.dumps({"topic": msg.topic, "status": status, "recv_ns": recv_ns,
                                           "latency_ms": tr.latency_ms[-1] if status == "ok" else None}) + "\n")

    def publish_value(self, asset: str, tag: str, value, unit: str, ts_ns: int, quality: str):
        self.cli.publish(f"{self.root}/{asset}/drive/{tag}",
                         json.dumps({"value": value, "unit": unit, "timestamp": iso(ts_ns), "quality": quality}), qos=1)

    async def poll_modbus(self, asset: str, stop: asyncio.Event):
        from pymodbus.client import AsyncModbusTcpClient
        cfg = self.plant["assets"][asset]["controller"]
        host = os.environ.get("PDM_MODBUS_HOST", cfg["host"])
        cli = AsyncModbusTcpClient(host, port=int(os.environ.get("PDM_MODBUS_PORT", cfg["port"])))
        await cli.connect()
        period = 1.0 / cfg.get("update_hz", 10)
        last = {}
        t0 = time.monotonic(); k = 0
        while not stop.is_set():
            ts = time.time_ns()
            try:
                rr = await cli.read_holding_registers(0, count=N_REGISTERS, device_id=cfg.get("unit_id", 1))
                if rr.isError():
                    raise IOError(str(rr))
                vals, q = decode_regs(rr.registers), "good"
                last = vals
                self.ctx_count["modbus_ok"] += 1
            except Exception:                         # noqa: BLE001 - connection or protocol error: mark bad
                vals, q = last, "bad"
                self.ctx_count["modbus_bad"] += 1
                if not cli.connected:
                    await cli.connect()
            for r in REGISTER_MAP:
                if r.tag in vals:
                    self.publish_value(asset, r.tag, vals[r.tag], r.unit, ts, q)
            k += 1
            await asyncio.sleep(max(0.0, t0 + k * period - time.monotonic()))
        cli.close()

    async def subscribe_opcua(self, asset: str, stop: asyncio.Event):
        from asyncua import Client
        from .controllers import OPCUA_NS, OPCUA_VARS
        cfg = self.plant["assets"][asset]["controller"]
        endpoint = os.environ.get("PDM_OPCUA_ENDPOINT", cfg["endpoint"])
        gw = self

        class Handler:
            def datachange_notification(self, node, val, data):
                name = names[node.nodeid]
                st = data.monitored_item.Value.StatusCode
                q = "good" if st.is_good() else ("bad" if st.is_bad() else "uncertain")
                ts = data.monitored_item.Value.SourceTimestamp
                ts_ns = int(ts.replace(tzinfo=dt.timezone.utc).timestamp() * 1e9) if ts else time.time_ns()
                gw.publish_value(asset, name, val, OPCUA_VARS[name][1], ts_ns, q)
                gw.ctx_count["opcua_updates"] += 1

        names = {}
        while not stop.is_set():                      # (re)connect: the server may start later or restart
            try:
                async with Client(endpoint) as client:
                    idx = await client.get_namespace_index(OPCUA_NS)
                    drive = await client.nodes.objects.get_child(
                        [f"{idx}:Plant", f"{idx}:Line1", f"{idx}:{asset}", f"{idx}:Drive"])
                    nodes = {n: await drive.get_child(f"{idx}:{n}") for n in OPCUA_VARS}
                    names.clear(); names.update({v.nodeid: k for k, v in nodes.items()})
                    sub = await client.create_subscription(100, Handler())
                    await sub.subscribe_data_change(list(nodes.values()))
                    while not stop.is_set():
                        await asyncio.sleep(1.0)
                        await client.check_connection()
                    await sub.delete()
            except Exception as e:                    # noqa: BLE001 - not reachable or lost: retry
                self.ctx_count["opcua_errors"] += 1
                print(f"OPC UA {endpoint}: {type(e).__name__}: {e}; retrying in 2 s", flush=True)
                await asyncio.sleep(2.0)

    def summary(self) -> dict:
        with self.lock:
            return {"nodes": {t: tr.summary() for t, tr in self.trackers.items()}, "context": dict(self.ctx_count)}

    def close(self):
        self.cli.loop_stop(); self.cli.disconnect()
        if self.log:
            self.log.close()


async def run(duration: float = 0.0, out: str | None = None, record: bool = False, modbus: bool = True,
              opcua: bool = True, plant_path: str | None = None) -> Gateway:
    plant = load_plant(plant_path) if plant_path else load_plant()
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
    gw = Gateway(plant, record, str(Path(out, "blocks.jsonl")) if out else None)
    stop = asyncio.Event()
    tasks = []
    for asset, a in plant["assets"].items():
        proto = a["controller"]["protocol"]
        if proto == "modbus_tcp" and modbus:
            tasks.append(asyncio.create_task(gw.poll_modbus(asset, stop)))
        if proto == "opcua" and opcua:
            tasks.append(asyncio.create_task(gw.subscribe_opcua(asset, stop)))
    t0 = time.monotonic()
    while not duration or time.monotonic() - t0 < duration:
        await asyncio.sleep(min(10.0, max(0.1, duration - (time.monotonic() - t0))) if duration else 10.0)
        gw.cli.publish(f"{gw.root}/gateway/stats", json.dumps(gw.summary()), qos=0)
    stop.set()
    for t in tasks:
        try:
            await asyncio.wait_for(t, 5)
        except Exception:                             # noqa: BLE001
            t.cancel()
    await asyncio.sleep(0.5)
    gw.close()
    if out:
        Path(out, "summary.json").write_text(json.dumps(gw.summary(), indent=1))
        if record:                                    # received ADC codes, in sequence order
            for i, (tp, tr) in enumerate(sorted(gw.trackers.items())):
                seqs = np.array(sorted(tr.blocks))
                np.savez(Path(out, f"received_{i}.npz"), topic=tp, seqs=seqs,
                         counts=np.concatenate([tr.blocks[s] for s in seqs]) if len(seqs) else np.array([], np.int32))
    return gw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--no-modbus", action="store_true")
    ap.add_argument("--no-opcua", action="store_true")
    a = ap.parse_args()
    asyncio.run(run(a.duration, a.out, a.record, not a.no_modbus, not a.no_opcua))


if __name__ == "__main__":
    main()
