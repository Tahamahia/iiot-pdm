# Phase 4 architecture: virtual field layer

The virtual plant replays real bearing recordings as if they came from sensors and drive controllers
on a production line. Downstream (Phase 5) an edge service diagnoses the bearings from what arrives
here, exactly as it would on a real line.

## ISA-95 levels

| Level | Here | Components (`src/pdm/field/`) |
|---|---|---|
| 0: process | the rotating machines M1, M2 (replayed recordings) | `plant.Scenario` (timeline of recordings, `configs/plant.yaml`) |
| 1: sensing, actuation | vibration nodes (accelerometer, front end, ADC), one per measurement point | `node.py`, `frontend.py`, `codec.py` |
| 2: control | M1 drive controller on Modbus TCP; M2 drive controller on OPC UA | `controllers.py`, `registers.py` |
| 2/3 boundary | edge gateway: ingest, check, contextualise, publish to the UNS | `gateway.py` |
| 3: operations | MQTT broker carrying the Unified Namespace; later the edge inference, historian, SCADA (Phase 5) | Eclipse Mosquitto (Docker) or amqtt (native) |

```
 M1 (CWRU replay, 12 kHz)                 M2 (Paderborn replay, 64 kHz, dev bearings only)
   |  vibration node 101  -- MQTT QoS1 --+     vibration node 201  -- MQTT QoS1 --+
   |  Modbus TCP server (10 Hz registers)|     OPC UA server (Plant/Line1/M2/Drive)|
   |            ^ poll 10 Hz             |               ^ subscription        |
   |            |                        v               |                     v
   +----------> gateway: reassemble blocks, gaps/dups/time checks, latency  <--+
                         republish context as JSON on the UNS
                                         |
                                 MQTT broker (UNS)  --> Phase 5: edge inference, InfluxDB, Grafana
```

## Data flows and topics (Unified Namespace)

The UNS root comes from `configs/plant.yaml`: `iiot/tripoli/lab/line1`. Below it the path follows
the plant: asset, then point or controller, then the signal.

| Topic | Publisher | Payload | QoS |
|---|---|---|---|
| `iiot/tripoli/lab/line1/M1/DE/vib/raw` | node 101 | binary block (below), 0.1 s each | 1 |
| `iiot/tripoli/lab/line1/M2/DE/vib/raw` | node 201 | binary block | 1 |
| `iiot/tripoli/lab/line1/M1/drive/<tag>` | gateway (from Modbus) | JSON value | 1 |
| `iiot/tripoli/lab/line1/M2/drive/<tag>` | gateway (from OPC UA) | JSON value | 1 |
| `iiot/tripoli/lab/line1/gateway/stats` | gateway | JSON: blocks, gaps, duplicates, latency per node, every 10 s | 0 |

JSON value payload: `{"value": 1797.0, "unit": "rpm", "timestamp": "2026-12-04T19:00:00.000000Z",
"quality": "good"}`. `quality` is `good` when the last read succeeded, `bad` otherwise (the last good
value is repeated with `bad`), and `uncertain` for an OPC UA status that is neither good nor bad.

### Vibration block (`pdm.field.codec`)

Little-endian, 40-byte header, then `count` int32 ADC codes:

| Offset | Size | Type | Field | Meaning |
|---|---|---|---|---|
| 0 | 4 | bytes | magic | `PDMV` |
| 4 | 1 | uint8 | version | 1 |
| 5 | 1 | uint8 | unit code | 0 count, 1 m/s², 2 g |
| 6 | 2 | uint16 | node id | 101 (M1 DE), 201 (M2 DE) |
| 8 | 4 | uint32 | sequence | +1 per block |
| 12 | 8 | int64 | t0_ns | UTC time of the first sample (ns) |
| 20 | 8 | float64 | fs | sampling rate (Hz) |
| 28 | 4 | uint32 | count | samples in the block (1200 at 12 kHz, 6400 at 64 kHz) |
| 32 | 8 | float64 | scale | physical units per count |
| 40 | 4·count | int32 | counts | ADC codes |

Sample i is `counts[i] * scale` at time `t0_ns + i * 1e9 / fs`.

### M1 Modbus TCP register map (`pdm.field.registers`)

Holding registers, function code 3, unit id 1, port 5020 natively (502 in Docker). 32-bit values
are big-endian word order (high word first).

| Address | Tag | Type | Scale | Unit | Source |
|---|---|---|---|---|---|
| 0 | speed | uint16 | ×10 | rpm | recording |
| 1 | load | uint16 | ×100 | hp | recording |
| 2 | motor_current | uint16 | ×100 | A | simulated: 2.0 + 1.6 × load |
| 3 | temperature | int16 | ×10 | °C | simulated: first order, 25 + 8 × load, τ = 60 s |
| 4 | status | uint16 | bits | | bit 0 running, bit 1 replay, bit 2 overtemperature (> 80 °C), bit 3 speed outside 1000–2000 rpm |
| 5–6 | heartbeat | uint32 | 1 | | +1 per update (10 Hz) |

### M2 OPC UA nodes (`pdm.field.controllers`)

Endpoint `opc.tcp://<host>:4840/pdm/`, namespace `urn:pdm:virtual-plant`. Objects
`Plant/Line1/M2/Drive`; Double variables, each with an `EngineeringUnit` property:

| Variable | Unit | Source (Paderborn channel, 0.1-s mean) |
|---|---|---|
| Speed | rpm | `speed` (4 kHz) |
| Torque | N·m | `torque` (4 kHz) |
| RadialForce | N | `force` (4 kHz) |
| BearingTemperature | °C | `temp` (1 Hz) |

Security: `None` this round. The configuration already has the certificate and key paths for
`Basic256Sha256` with `SignAndEncrypt` (`plant.yaml`: `security: basic256sha256_sign_encrypt`).

## Design decisions (one line each)

* **Binary blocks, not JSON, for waveforms:** 4 bytes per sample instead of ~10, and the exact ADC
  codes arrive.
* **0.1-s blocks:** that is 10 messages/s per node. The block is short enough for latency to matter
  and long enough that header and broker overhead stay below 1 %.
* **The timestamp is the sample clock, not the arrival time:** t0 = start + n / fs. Network jitter
  then never moves samples in time, and gaps show up as missing sequence numbers.
* **Deadline-based pacing on a monotonic clock:** deadline_k = t_start + k · 0.1 s, computed from k
  and never from the previous wake-up. Lateness does not accumulate and wall-clock steps (NTP) do
  not disturb it.
* **MQTT QoS 1:** the broker stores and retries, so a block is lost only if a client dies.
  Duplicates are possible and the gateway drops them by sequence number.
* **One process per measurement point:** a slow node cannot stall another, and capacity scales with
  cores.
* **Two protocols on purpose:** brown-field lines mix legacy Modbus PLCs and OPC UA drives, so the
  gateway must normalise both into one UNS.
* **Modbus scaled integers with a documented map:** this is how real drives expose values. The
  scale and word order are written down because they are the usual source of integration errors.
* **OPC UA subscription rather than polling:** the server pushes changes with source timestamps and
  status codes, which become UNS quality.
* **UNS topic tree by ISA-95 path:** any consumer finds data by plant location without knowing
  which protocol produced it.
* **Front-end presets (wired IEPE 24-bit, wireless MEMS 16-bit ±16 g):** they test whether the
  diagnosis survives realistic quantisation and clipping (B6 measures the DAES difference).
* **M2 replays dev bearings only:** the Paderborn test split stays locked
  (`pdm.datasets.paderborn`), even for the demo.
* **Docker Compose for the deployment, native processes for tests:** the same Python image runs
  every role. Tests do not need Docker, so pytest runs anywhere.
* **Native broker = amqtt (pure Python, in `.venv`):** nothing is installed system-wide. Mosquitto
  2 with password authentication is the broker in Docker.
* **Docker details:** the broker's password file is written at every start from `PDM_MQTT_PASSWORD`
  (`.env`, git-ignored) and owned by the `mosquitto` user; anonymous clients are refused. The CWRU
  mirror is mounted directly (`PDM_CWRU_DIR`), because `data/cwru` is a Windows junction that a
  container cannot follow. The gateway re-subscribes to OPC UA every 2 s until the M2 controller
  answers, so start order does not matter. Dependencies sit in their own image layer, so a code
  change rebuilds in seconds. Check: `scripts/phase4_docker_check.py` ->
  `results/phase4/docker_check.md`.
