"""Phase 4 / B6: validation of the virtual field layer, run natively (amqtt broker on localhost).

1. Bit-exact replay. The full stack runs for --minutes (default 5):
   * native broker, both controllers and both vibration nodes (M1 CWRU 12 kHz, M2 Paderborn
     64 kHz), all with the wired 24-bit preset and no noise, plus the gateway recording every block;
   * the received ADC codes of every node are compared with the codes regenerated offline from
     the scenario (pdm.field.plant.Scenario + the same front end).
   Reported: blocks lost and duplicated, time errors, bit-exact yes/no.
2. Effective sample rate in ppm:
   * at the node, from its publish times on the monotonic clock (least-squares slope of publish
     time vs samples);
   * at the gateway, from arrival times.
3. Latency (receive time minus end of the block's last sample) and jitter
   (|inter-arrival - 0.1 s|), p50 / p95 / p99.
4. Capacity: N simultaneous 64 kHz nodes (M2 replay, distinct node ids and topics) for --cap-seconds
   each, N = 1, 2, 4, 8, 16, 24, 32, 48, 64, stopping after the first N that fails. Real time means:
   * no block lost;
   * max node lateness < 0.1 s (one block);
   * gateway p99 latency < 100 ms.
   CPU (sum over the node, gateway and broker processes, % of one core) and resident memory are
   sampled every second with psutil.
5. DAES transparency per front-end preset (offline). Max |DAES(original) - DAES(digitised)| and
   the same for the comb evidence. Inputs: the first 1 s of every CWRU drive-end record of the M1
   scenario, and of the Paderborn dev records of the M2 scenario. Each preset is run without noise
   and with a broadband noise floor (wired IEPE: 0.0005 g RMS; wireless MEMS: 0.004 g RMS). These
   are typical orders of magnitude, not datasheet values.

Outputs: results/phase4/validation.jsonl, summary.md, fig12_phase4_latency.png,
fig13_phase4_capacity.png.

Usage:  python scripts/phase4_validate.py [--minutes 5] [--cap-seconds 30]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from pdm.bearing import PADERBORN_6203, SKF_6205
from pdm.daes_rule import comb
from pdm.dsp.daes import daes
from pdm.field.frontend import preset
from pdm.field.plant import Scenario, load_plant

PY = sys.executable
ENV = {**os.environ, "PYTHONPATH": str(Path("src").resolve()), "PYTHONIOENCODING": "utf-8"}
NOISE = {"wired_iepe_24bit": 0.0005, "wireless_mems_16bit_16g": 0.004}


def spawn(args, log):
    return subprocess.Popen([PY, "-m", *args], env=ENV, stdout=open(log, "w"), stderr=subprocess.STDOUT)


def wait_port(port, timeout=20):
    import socket
    t = time.time()
    while time.time() - t < timeout:
        try:
            socket.create_connection(("127.0.0.1", port), 0.5).close(); return True
        except OSError:
            time.sleep(0.2)
    raise RuntimeError(f"port {port} not open")


def rate_ppm(t, samples_per_block, fs):
    """Least-squares slope of time vs cumulative samples -> effective rate, in ppm of fs."""
    n = np.arange(len(t)) * samples_per_block
    slope = np.polyfit(n, np.asarray(t) - t[0], 1)[0]
    return float((1 / slope / fs - 1) * 1e6)


def end_to_end_ppm(t, samples_per_block, fs):
    """Effective rate over the whole run: samples between the first and the last publish divided by
    the monotonic time between them, in ppm of fs (a one-off stall that is caught up does not bias it)."""
    return float(((len(t) - 1) * samples_per_block / (t[-1] - t[0]) / fs - 1) * 1e6)


class Sampler:
    """CPU and memory of the given processes and all their children (on Windows the venv
    python.exe is a launcher whose child is the real interpreter).

    CPU = sum over processes of (user + system CPU time used while sampled) / wall time, in % of
    one core (cpu_times, not cpu_percent, whose 15.6 ms tick on Windows rounds idle nodes to 0).
    Memory = largest sum of resident set sizes seen in one sample."""

    def __init__(self, procs):
        import psutil
        self.ps = [psutil.Process(p.pid) for p in procs]
        self.first, self.last = {}, {}
        self.t0 = time.monotonic()
        self.rss = []

    def sample(self):
        r = 0.0
        for p in self.ps:
            try:
                for q in [p, *p.children(recursive=True)]:
                    ct = q.cpu_times()
                    t = ct.user + ct.system
                    self.first.setdefault(q.pid, t)
                    self.last[q.pid] = t
                    r += q.memory_info().rss
            except Exception:                         # noqa: BLE001 - process ended
                pass
        self.rss.append(r / 2 ** 20)
        self.t1 = time.monotonic()

    def cpu_pct(self) -> float:
        used = sum(self.last[k] - self.first[k] for k in self.last)
        return 100.0 * used / max(1e-9, self.t1 - self.t0)


def replay(out: Path, minutes: float):
    tmp = out / "run_replay"; tmp.mkdir(parents=True, exist_ok=True)
    broker = spawn(["pdm.field.broker"], tmp / "broker.log"); wait_port(1883)
    # common stream start, far enough ahead that controllers, gateway and nodes are all up before
    # it (a node that starts after its epoch publishes the missed blocks at once to catch up)
    epoch = time.time_ns() + 12_000_000_000
    dur = 60 * minutes
    procs = [spawn(["pdm.field.controllers", "--asset", "M1", "--duration", str(dur + 25), "--epoch-ns", str(epoch)], tmp / "m1.log"),
             spawn(["pdm.field.controllers", "--asset", "M2", "--duration", str(dur + 25), "--epoch-ns", str(epoch)], tmp / "m2.log")]
    wait_port(5020); wait_port(4840)
    gw = spawn(["pdm.field.gateway", "--duration", str(dur + 18), "--out", str(tmp / "gateway"), "--record"], tmp / "gw.log")
    time.sleep(2.5)
    nodes = [spawn(["pdm.field.node", "--asset", a, "--duration", str(dur), "--epoch-ns", str(epoch),
                    "--log", str(tmp / f"node_{a}.jsonl")], tmp / f"node_{a}.log") for a in ("M1", "M2")]
    smp = Sampler([broker, gw, *nodes, *procs])
    while gw.poll() is None:
        time.sleep(1); smp.sample()
    for p in nodes + procs:
        p.wait(30)
    broker.terminate(); broker.wait(10)
    summ = json.loads((tmp / "gateway" / "summary.json").read_text())
    plant = load_plant()
    res = {"duration_s": dur, "context": summ["context"], "cpu_pct_mean": smp.cpu_pct(),
           "rss_mb_max": float(np.max(smp.rss)), "nodes": {}}
    for f in sorted((tmp / "gateway").glob("received_*.npz")):
        z = np.load(f)
        asset = str(z["topic"]).split("/")[-4]
        scn = Scenario(plant, asset, "DE")
        unit = plant["assets"][asset]["unit"]
        fe = preset(plant["assets"][asset]["points"]["DE"]["frontend"])
        B = int(round(0.1 * scn.fs))
        nb = int(dur / 0.1)
        expect = np.concatenate([fe.digitise(scn.samples(k * B, B), unit)[0] for k in range(nb)])
        got = z["counts"]
        seqs = z["seqs"]
        ok_seq = np.array_equal(seqs, np.arange(nb))
        bit_exact = ok_seq and np.array_equal(got, expect)
        log = [json.loads(l) for l in open(tmp / f"node_{asset}.jsonl")]
        g = summ["nodes"][str(z["topic"])]
        res["nodes"][asset] = {
            "fs": scn.fs, "blocks_sent": len(log), "blocks_received": g["received"], "lost": g["lost"],
            "duplicates": g["duplicates"], "time_errors": g["time_errors"],
            "missing_at_end": int(nb - len(seqs)), "bit_exact": bool(bit_exact),
            "max_abs_count_diff": int(np.abs(got.astype(np.int64) - expect[:len(got)]).max()) if len(got) else None,
            "effective_rate_ppm_node": end_to_end_ppm([r["t_pub_mono"] for r in log], B, scn.fs),
            "effective_rate_ppm_node_lsq": rate_ppm([r["t_pub_mono"] for r in log], B, scn.fs),
            "effective_rate_ppm_gateway": g.get("effective_rate_ppm_arrival"),
            "node_lateness_ms_p99": float(np.percentile([r["late_s"] for r in log], 99) * 1e3),
            "node_lateness_ms_max": float(np.max([r["late_s"] for r in log]) * 1e3),
            **{k: g[k] for k in g if k.startswith(("latency", "jitter"))}}
    lat = {}
    for l in open(tmp / "gateway" / "blocks.jsonl"):
        r = json.loads(l)
        if r["latency_ms"] is not None:
            lat.setdefault(r["topic"].split("/")[-4], []).append(r["latency_ms"])
    return res, lat


def capacity(out: Path, seconds: float, levels=(1, 2, 4, 8, 16, 24, 32, 48, 64)):
    tmp = out / "run_capacity"; tmp.mkdir(parents=True, exist_ok=True)
    rows = []
    for N in levels:
        broker = spawn(["pdm.field.broker"], tmp / f"broker_{N}.log"); wait_port(1883)
        gw = spawn(["pdm.field.gateway", "--duration", str(seconds + 9), "--out", str(tmp / f"gw_{N}"),
                    "--no-modbus", "--no-opcua"], tmp / f"gw_{N}.log")
        time.sleep(2.5)
        epoch = time.time_ns() + 4_000_000_000
        nodes = [spawn(["pdm.field.node", "--asset", "M2", "--duration", str(seconds), "--node-id", str(1000 + i),
                        "--epoch-ns", str(epoch), "--log", str(tmp / f"n{N}_{i}.jsonl")], tmp / f"n{N}_{i}.log")
                 for i in range(N)]
        smp = Sampler([broker, gw, *nodes])
        while gw.poll() is None:
            time.sleep(1); smp.sample()
        for p in nodes:
            p.wait(30)
        broker.terminate(); broker.wait(10)
        s = json.loads((tmp / f"gw_{N}" / "summary.json").read_text())["nodes"]
        late = [json.loads(l)["late_s"] for i in range(N) for l in open(tmp / f"n{N}_{i}.jsonl")]
        sent = sum(1 for i in range(N) for _ in open(tmp / f"n{N}_{i}.jsonl"))
        recv = sum(v["received"] for v in s.values())
        lost = N * int(seconds / 0.1) - recv          # skipped or never delivered
        p99 = max((v.get("latency_ms_p99", np.inf) for v in s.values()), default=np.inf)
        row = {"n_nodes": N, "blocks_expected": N * int(seconds / 0.1), "blocks_sent": sent, "blocks_received": recv,
               "lost": int(lost), "duplicates": sum(v["duplicates"] for v in s.values()),
               "latency_ms_p99_worst_node": float(p99), "node_lateness_ms_max": float(max(late) * 1e3),
               "node_lateness_ms_p99": float(np.percentile(late, 99) * 1e3),
               "cpu_pct_mean": smp.cpu_pct(),
               "rss_mb_max": float(np.max(smp.rss)), "mb_per_s": N * 64000 * 4 / 2 ** 20}
        row["real_time"] = bool(row["lost"] == 0 and row["node_lateness_ms_max"] < 100 and p99 < 100)
        rows.append(row); print(json.dumps(row), flush=True)
        if not row["real_time"]:
            break
    return rows


def transparency():
    plant = load_plant()
    rows = []
    for asset, bearing in (("M1", SKF_6205), ("M2", PADERBORN_6203)):
        scn = Scenario(plant, asset, "DE")
        unit = plant["assets"][asset]["unit"]
        recs = list({id(seg[3]): seg[3] for seg in scn.segments}.values())
        for name in ("wired_iepe_24bit", "wireless_mems_16bit_16g"):
            for noise in (0.0, NOISE[name]):
                fe = preset(name, noise_rms_g=noise, seed=1)
                dD, dC, clip = [], [], 0
                for rec in recs:
                    x = rec.x[:int(rec.fs)]
                    c, nc = fe.digitise(x, unit)
                    xq = (c * fe.scale(unit)).astype(np.float32)
                    D0, D1 = daes(x, rec.fs, rec.rpm, bearing), daes(xq, rec.fs, rec.rpm, bearing)
                    dD.append(np.abs(D0 - D1).max()); dC.append(np.abs(comb(D0) - comb(D1)).max()); clip += nc
                rows.append({"asset": asset, "preset": name, "noise_rms_g": noise, "n_records": len(dD),
                             "range_g": fe.range_g(), "lsb": fe.scale(unit), "unit": unit,
                             "daes_max_abs_diff": float(max(dD)), "comb_max_abs_diff": float(max(dC)),
                             "clipped_samples": int(clip)})
                print(json.dumps(rows[-1]), flush=True)
    return rows


def write(out, rep, lat, cap, tr, runtime):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, INK2 = "#191919", "#666666"
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    for (a, v), col in zip(sorted(lat.items()), ("#257de0", "#f47230")):
        v = np.sort(v)
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, lw=1.2,
                label=f"{a} ({rep['nodes'][a]['fs'] / 1000:.0f} kHz, {len(v)} blocks)")
    ax.set_xscale("log"); ax.set_xlabel("end-to-end latency per block (ms)"); ax.set_ylabel("cumulative fraction")
    ax.set_title(f"Phase 4: block latency, node -> broker -> gateway, {rep['duration_s'] / 60:.0f}-min replay (native)",
                 loc="left", fontsize=8, color=INK)
    ax.legend(frameon=False, fontsize=7); ax.grid(True, color="#e6e6e6")
    fig.savefig(out / "fig12_phase4_latency.png", dpi=200, bbox_inches="tight")
    if cap:
        fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
        n = [r["n_nodes"] for r in cap]
        ax[0].plot(n, [r["cpu_pct_mean"] for r in cap], "o-", color=INK); ax[0].set_ylabel("CPU (% of one core)")
        ax[1].plot(n, [r["latency_ms_p99_worst_node"] for r in cap], "o-", color="#257de0", label="gateway p99 latency")
        ax[1].plot(n, [r["node_lateness_ms_max"] for r in cap], "s--", color="#f47230", label="node max lateness")
        ax[1].axhline(100, color=INK2, lw=0.7, ls=":"); ax[1].set_yscale("log"); ax[1].set_ylabel("ms")
        ax[1].legend(frameon=False, fontsize=7)
        for a in ax:
            a.set_xlabel("simultaneous 64 kHz nodes"); a.grid(True, color="#e6e6e6")
        fig.suptitle("Phase 4: capacity on this PC (native amqtt broker)", x=0.01, ha="left", fontsize=8.5)
        fig.tight_layout()
        fig.savefig(out / "fig13_phase4_capacity.png", dpi=200, bbox_inches="tight")
    L = ["# Phase 4 / B6: validation of the virtual field layer (native run)", "",
         "Generated by `scripts/phase4_validate.py` from `validation.jsonl`. Broker: amqtt (pure Python, localhost), "
         "because the Docker daemon was not running; the Mosquitto deployment (`docker-compose.yml`) was not measured.",
         f"Total runtime {runtime / 60:.1f} min.", "",
         f"## Replay ({rep['duration_s'] / 60:.0f} min, both machines, wired 24-bit preset, no noise)", "",
         "| Node | fs (Hz) | blocks sent | received | lost | duplicated | time errors | bit-exact | rate at node, first to last block (ppm) "
         "| rate, least-squares slope: node / gateway (ppm) | latency p50 / p95 / p99 (ms) | jitter p50 / p95 / p99 (ms) | node lateness p99 / max (ms) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a, r in sorted(rep["nodes"].items()):
        L.append(f"| {a} DE | {r['fs']:.0f} | {r['blocks_sent']} | {r['blocks_received']} | {r['lost']} | {r['duplicates']} "
                 f"| {r['time_errors']} | {'yes' if r['bit_exact'] else 'NO'} | {r['effective_rate_ppm_node']:+.1f} "
                 f"| {r['effective_rate_ppm_node_lsq']:+.1f} / {r['effective_rate_ppm_gateway']:+.1f} | {r['latency_ms_p50']:.2f} / {r['latency_ms_p95']:.2f} / "
                 f"{r['latency_ms_p99']:.2f} | {r['jitter_ms_p50']:.2f} / {r['jitter_ms_p95']:.2f} / {r['jitter_ms_p99']:.2f} "
                 f"| {r['node_lateness_ms_p99']:.2f} / {r['node_lateness_ms_max']:.2f} |")
    c = rep["context"]
    L += ["", f"Controllers during the replay: Modbus reads {c['modbus_ok']} good / {c['modbus_bad']} bad; "
          f"OPC UA data changes received {c['opcua_updates']}. Whole stack: CPU {rep['cpu_pct_mean']:.0f} % of one core "
          f"(mean), memory {rep['rss_mb_max']:.0f} MB (max, sum of processes).", "",
          "## Capacity: simultaneous 64 kHz nodes", "",
          "| nodes | payload rate (MB/s) | blocks expected / received | lost | duplicated | gateway p99 latency (ms, worst node) "
          "| node lateness p99 / max (ms) | CPU (% of one core) | memory (MB) | real time |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in cap:
        L.append(f"| {r['n_nodes']} | {r['mb_per_s']:.2f} | {r['blocks_expected']} / {r['blocks_received']} | {r['lost']} "
                 f"| {r['duplicates']} | {r['latency_ms_p99_worst_node']:.1f} | {r['node_lateness_ms_p99']:.1f} / "
                 f"{r['node_lateness_ms_max']:.1f} | {r['cpu_pct_mean']:.0f} | {r['rss_mb_max']:.0f} | {'yes' if r['real_time'] else 'no'} |")
    ok = [r["n_nodes"] for r in cap if r["real_time"]]
    lim = (f"every tested level met real time, up to **{max(ok)} nodes**; the limit was not reached" if cap and cap[-1]["real_time"]
           else f"largest real-time level: **{max(ok) if ok else 0} nodes**")
    L += ["", f"Real time = no loss, node lateness < 100 ms, gateway p99 latency < 100 ms: {lim}. {os.cpu_count()} logical "
          "CPUs. CPU is the CPU time of the node, gateway and broker processes while sampled (1 s), so it is approximate.", "",
          "## DAES transparency of the front end (offline, first 1 s of each scenario recording)", "",
          "| Machine | preset | range (g) | LSB | noise (g RMS) | records | clipped samples | max abs diff DAES | max abs diff comb evidence |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in tr:
        L.append(f"| {r['asset']} | {r['preset']} | {r['range_g']:.0f} | {r['lsb']:.3g} {r['unit']} | {r['noise_rms_g']:g} "
                 f"| {r['n_records']} | {r['clipped_samples']} | {r['daes_max_abs_diff']:.3g} | {r['comb_max_abs_diff']:.3g} |")
    L += ["", "DAES values are log levels clipped to [-3, 8]; the comb rule's thresholds are in z units of the comb "
          "evidence (E7: 2.6-3.0)."]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--cap-seconds", type=float, default=30.0)
    ap.add_argument("--out", default="results/phase4")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr = transparency()
    rep, lat = replay(out, a.minutes)
    print(json.dumps(rep), flush=True)
    cap = capacity(out, a.cap_seconds)
    runtime = time.time() - t0
    with open(out / "validation.jsonl", "w") as f:
        f.write(json.dumps({"kind": "replay", **rep}) + "\n")
        for r in cap:
            f.write(json.dumps({"kind": "capacity", **r}) + "\n")
        for r in tr:
            f.write(json.dumps({"kind": "transparency", **r}) + "\n")
        f.write(json.dumps({"kind": "runtime", "seconds": runtime}) + "\n")
    write(out, rep, lat, cap, tr, runtime)
    print((out / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
