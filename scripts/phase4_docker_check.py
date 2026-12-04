"""Phase 4: check the Docker Compose deployment (Mosquitto 2 with password authentication).

Run after `docker compose up -d`. From the host, for --seconds (default 120):
  1. an anonymous MQTT connection must be refused, and one with a wrong password too;
  2. with the credentials of .env, subscribe to every vibration topic and to the drive tags
     published by the gateway (Modbus M1, OPC UA M2) and the gateway statistics;
  3. every received block is checked against the scenario: the stream is a pure function of the
     sample index, so block seq k must equal the front end applied to samples k*B .. k*B+B-1
     (bit-exact), and the sequence must have no gaps or duplicates;
  4. the gateway's own statistics (measured inside Docker, same clock as the nodes) give latency,
     jitter, losses and the Modbus / OPC UA read counts.
Latency measured on the host is not reported: the host clock and the Docker VM clock differ.

Outputs: results/phase4/docker_check.jsonl and docker_check.md.

Usage:  python scripts/phase4_docker_check.py [--seconds 120]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import paho.mqtt.client as mqtt

from pdm.field.codec import decode
from pdm.field.frontend import preset
from pdm.field.plant import Scenario, load_plant


def env_password(path=".env"):
    for line in Path(path).read_text().splitlines():
        if line.startswith("PDM_MQTT_PASSWORD="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("PDM_MQTT_PASSWORD not in .env")


def try_connect(user=None, pw=None, timeout=5.0):
    """Return the CONNACK reason code (0 = accepted) as a string."""
    res = {}
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"check-{time.time_ns()}")
    if user:
        c.username_pw_set(user, pw)
    c.on_connect = lambda cl, ud, fl, rc, pr: res.setdefault("rc", str(rc))
    try:
        c.connect("127.0.0.1", 1883, 10)
        c.loop_start()
        t = time.time()
        while "rc" not in res and time.time() - t < timeout:
            time.sleep(0.05)
    except Exception as e:                            # noqa: BLE001 - refused at TCP/MQTT level
        res["rc"] = f"{type(e).__name__}: {e}"
    finally:
        c.loop_stop(); c.disconnect()
    return res.get("rc", "timeout")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--out", default="results/phase4")
    a = ap.parse_args()
    out = Path(a.out)
    plant = load_plant()
    root = plant["uns_root"]
    pw = env_password()
    auth = {"anonymous": try_connect(), "wrong_password": try_connect("pdm", pw + "x"), "valid": try_connect("pdm", pw)}
    print(json.dumps(auth), flush=True)

    blocks, drive, stats = {}, {}, []
    lock = threading.Lock()

    def on_msg(cl, ud, m):
        with lock:
            if m.topic.endswith("/vib/raw"):
                h, c = decode(m.payload)
                blocks.setdefault(m.topic, []).append((h.seq, h.count, c.copy()))
            elif "/drive/" in m.topic:
                drive.setdefault(m.topic, []).append(json.loads(m.payload))
            elif m.topic.endswith("gateway/stats"):
                stats.append(json.loads(m.payload))

    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="docker-check")
    c.username_pw_set("pdm", pw)
    c.on_message = on_msg
    c.connect("127.0.0.1", 1883, 30)
    c.subscribe([(f"{root}/+/+/vib/raw", 1), (f"{root}/+/drive/+", 1), (f"{root}/gateway/stats", 0)])
    c.loop_start()
    time.sleep(a.seconds)
    c.loop_stop(); c.disconnect()

    res = {"seconds": a.seconds, "auth": auth, "nodes": {}, "drive": {}}
    for tp, bl in blocks.items():
        asset = tp.split("/")[-4]
        scn = Scenario(plant, asset, "DE")
        unit = plant["assets"][asset]["unit"]
        fe = preset(plant["assets"][asset]["points"]["DE"]["frontend"])
        seqs = [s for s, _, _ in bl]
        B = bl[0][1]
        exact = all(np.array_equal(cnt, fe.digitise(scn.samples(s * B, B), unit)[0]) for s, _, cnt in bl)
        d = np.diff(seqs)
        res["nodes"][asset] = {"topic": tp, "blocks": len(bl), "first_seq": int(seqs[0]), "last_seq": int(seqs[-1]),
                               "gaps": int(np.sum(d[d > 1] - 1)), "duplicates": int(np.sum(d == 0)),
                               "out_of_order": int(np.sum(d < 0)), "bit_exact": bool(exact),
                               "fs": scn.fs, "samples_per_block": B}
    for tp, v in sorted(drive.items()):
        q = [x["quality"] for x in v]
        res["drive"][tp.split(f"{root}/", 1)[1]] = {"messages": len(v), "good": q.count("good"),
                                                     "last_value": v[-1]["value"], "unit": v[-1]["unit"]}
    res["gateway_stats_last"] = stats[-1] if stats else None
    ps = subprocess.run(["docker", "compose", "ps", "--format", "json"], capture_output=True, text=True).stdout
    res["containers"] = [{"service": j["Service"], "state": j["State"], "status": j["Status"]}
                         for j in (json.loads(l) for l in ps.splitlines() if l.strip())]
    (out / "docker_check.jsonl").write_text(json.dumps(res) + "\n")

    L = ["# Phase 4: Docker Compose deployment check (Mosquitto 2, password authentication)", "",
         "Generated by `scripts/phase4_docker_check.py` from `docker_check.jsonl`. Stack: `docker compose up -d` "
         "(broker, M1 Modbus controller, M2 OPC UA controller, two vibration nodes, gateway), subscriber on the host "
         f"for {a.seconds:.0f} s.", "",
         "## Authentication", "", "| Connection | CONNACK |", "|---|---|"]
    L += [f"| {k.replace('_', ' ')} | {v} |" for k, v in auth.items()]
    L += ["", "## Vibration blocks received on the host", "",
          "| Node | fs (Hz) | blocks | seq range | gaps | duplicates | out of order | bit-exact vs scenario |",
          "|---|---|---|---|---|---|---|---|"]
    for asset, r in sorted(res["nodes"].items()):
        L.append(f"| {asset} DE | {r['fs']:.0f} | {r['blocks']} | {r['first_seq']}-{r['last_seq']} | {r['gaps']} | "
                 f"{r['duplicates']} | {r['out_of_order']} | {'yes' if r['bit_exact'] else 'NO'} |")
    g = res["gateway_stats_last"]
    if g:
        L += ["", "## Gateway statistics (inside Docker, since the gateway started)", "",
              "| Node | received | lost | duplicates | time errors | latency p50 / p95 / p99 (ms) | jitter p50 / p95 / p99 (ms) |",
              "|---|---|---|---|---|---|---|"]
        for tp, r in sorted(g["nodes"].items()):
            L.append(f"| {tp.split('/')[-4]} DE | {r['received']} | {r['lost']} | {r['duplicates']} | {r['time_errors']} | "
                     f"{r.get('latency_ms_p50', float('nan')):.2f} / {r.get('latency_ms_p95', float('nan')):.2f} / "
                     f"{r.get('latency_ms_p99', float('nan')):.2f} | {r.get('jitter_ms_p50', float('nan')):.2f} / "
                     f"{r.get('jitter_ms_p95', float('nan')):.2f} / {r.get('jitter_ms_p99', float('nan')):.2f} |")
        cx = g["context"]
        L += ["", f"Controller reads by the gateway: Modbus {cx['modbus_ok']} good / {cx['modbus_bad']} bad; OPC UA data "
              f"changes {cx['opcua_updates']}."]
    L += ["", "## Drive tags on the UNS (published by the gateway)", "", "| Topic | messages | good | last value |",
          "|---|---|---|---|"]
    L += [f"| {k} | {v['messages']} | {v['good']} | {v['last_value']:.4g} {v['unit']} |" for k, v in res["drive"].items()]
    L += ["", "Containers: " + ", ".join(f"{c['service']} {c['state']}" for c in res["containers"]) + "."]
    (out / "docker_check.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
