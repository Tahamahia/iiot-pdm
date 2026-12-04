"""Vibration node emulator: one process per measurement point.

Every 0.1 s the node takes the next block of the scenario stream (pdm.field.plant.Scenario),
digitises it with its front end (pdm.field.frontend), packs it (pdm.field.codec) and publishes it
with MQTT QoS 1 on <uns_root>/<asset>/<point>/vib/raw.

Pacing is deadline-based on a monotonic clock: block k (samples k*B .. k*B+B-1, B = 0.1 fs) is
complete at deadline_k = t_start + (k+1) * B / fs and is published then. The deadline is computed
from k, never from the time of the previous wake-up, so oversleeping once does not delay all later
blocks (no accumulated drift). t0_ns of block k = start_utc_ns + round(k * B * 1e9 / fs): the
sample clock, not the publish time.

Usage:
  python -m pdm.field.node --asset M1 --point DE [--preset wired_iepe_24bit] [--noise-g 0]
         [--duration 300] [--log node.jsonl] [--epoch-ns <UTC ns>]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .codec import UNIT_CODES, BlockHeader, encode
from .frontend import preset
from .plant import Scenario, load_plant

BLOCK_S = 0.1


class Pacer:
    """deadline_k = t_start + (k+1) * period on the given monotonic clock."""

    def __init__(self, period: float, clock=time.monotonic, sleep=time.sleep, t_start: float | None = None):
        self.period, self.clock, self.sleep = period, clock, sleep
        self.t_start = clock() if t_start is None else t_start
        self.k = 0

    def deadline(self, k: int) -> float:
        return self.t_start + (k + 1) * self.period

    def wait(self) -> float:
        """Sleep until the deadline of the current block; return its lateness (s, >= 0) and advance."""
        d = self.deadline(self.k)
        now = self.clock()
        if d > now:
            self.sleep(d - now)
            now = self.clock()
        self.k += 1
        return max(0.0, now - d)


def mqtt_client(plant: dict, client_id: str):
    import paho.mqtt.client as mqtt
    b = plant["broker"]
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
    user = os.environ.get("PDM_MQTT_USER", b.get("username"))
    if user:
        c.username_pw_set(user, os.environ.get(b.get("password_env", "PDM_MQTT_PASSWORD"), ""))
    c.max_inflight_messages_set(200)
    c.max_queued_messages_set(0)
    host = os.environ.get("PDM_MQTT_HOST", b["host"])
    port = int(os.environ.get("PDM_MQTT_PORT", b["port"]))
    c.connect(host, port, keepalive=30)
    c.loop_start()
    return c


def topic(plant: dict, asset: str, point: str) -> str:
    return f"{plant['uns_root']}/{asset}/{point}/vib/raw"


def run(asset: str, point: str, preset_name: str | None = None, noise_g: float = 0.0, duration: float = 0.0,
        log: str | None = None, epoch_ns: int | None = None, plant_path: str | None = None, node_id: int | None = None):
    plant = load_plant(plant_path) if plant_path else load_plant()
    scn = Scenario(plant, asset, point)
    pcfg = plant["assets"][asset]["points"][point]
    fe = preset(preset_name or pcfg["frontend"], noise_rms_g=noise_g, seed=pcfg["node_id"])
    unit = plant["assets"][asset]["unit"]
    nid = node_id if node_id is not None else pcfg["node_id"]
    fs = scn.fs
    B = int(round(BLOCK_S * fs))
    scale = fe.scale(unit)
    cli = mqtt_client(plant, f"node-{asset}-{point}-{nid}-{os.getpid()}")
    tp = topic(plant, asset, point) if node_id is None else f"{topic(plant, asset, point)}/{nid}"
    # the stream starts at epoch_ns (UTC): wait for it, or, if it is past, align the deadlines to it
    start_ns = epoch_ns if epoch_ns is not None else time.time_ns()
    wait = (start_ns - time.time_ns()) / 1e9
    if wait > 0:
        time.sleep(wait)
    pacer = Pacer(B / fs, t_start=time.monotonic() - (time.time_ns() - start_ns) / 1e9)
    fh = open(log, "w") if log else None
    n_blocks = int(duration / BLOCK_S) if duration else None
    k, clipped = 0, 0
    try:
        while n_blocks is None or k < n_blocks:
            counts, nc = fe.digitise(scn.samples(k * B, B), unit)
            clipped += nc
            h = BlockHeader(nid, k, start_ns + int(round(k * B * 1e9 / fs)), fs, B, scale, UNIT_CODES[unit])
            payload = encode(h, counts)
            late = pacer.wait()
            t_pub = time.monotonic()
            cli.publish(tp, payload, qos=1)
            if fh:
                fh.write(json.dumps({"seq": k, "t_pub_mono": t_pub, "t_pub_ns": time.time_ns(), "late_s": late,
                                     "clipped": nc}) + "\n")
            k += 1
    finally:
        if fh:
            fh.close()
        time.sleep(0.5)
        cli.loop_stop(); cli.disconnect()
    return {"blocks": k, "clipped_samples": clipped}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", required=True)
    ap.add_argument("--point", default="DE")
    ap.add_argument("--preset", default=None)
    ap.add_argument("--noise-g", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=0.0, help="seconds (0: run until stopped)")
    ap.add_argument("--log", default=None)
    ap.add_argument("--epoch-ns", type=int, default=None)
    ap.add_argument("--plant", default=None)
    ap.add_argument("--node-id", type=int, default=None, help="override (capacity test: many nodes per point)")
    a = ap.parse_args()
    print(json.dumps(run(a.asset, a.point, a.preset, a.noise_g, a.duration, a.log, a.epoch_ns, a.plant, a.node_id)))


if __name__ == "__main__":
    main()
