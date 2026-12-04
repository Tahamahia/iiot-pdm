"""Drive controllers of the virtual plant: M1 on Modbus TCP, M2 on OPC UA (docs/architecture.md).

Both update at 10 Hz from the scenario context at stream time t = (now - epoch), so they follow
the same timeline as the vibration nodes when given the same --epoch-ns.

  M1  pymodbus TCP server, holding registers as in pdm.field.registers.REGISTER_MAP.
  M2  asyncua server, Plant/Line1/M2/Drive/{Speed, Torque, RadialForce, BearingTemperature}
      (Double, with an EngineeringUnit property), from the Paderborn side channels.
      Security None this round; "basic256sha256_sign_encrypt" in plant.yaml switches to
      Basic256Sha256 SignAndEncrypt with the configured certificate and key.

Environment overrides (Docker): PDM_BIND_HOST, PDM_MODBUS_PORT, PDM_OPCUA_BIND.

Usage:  python -m pdm.field.controllers --asset M1|M2 [--duration 0] [--epoch-ns <UTC ns>]
"""
from __future__ import annotations

import argparse
import asyncio
import os
import time

from .plant import ROOT, Scenario, load_plant
from .registers import N_REGISTERS, M1Process, encode

OPCUA_NS = "urn:pdm:virtual-plant"
OPCUA_VARS = {"Speed": ("speed", "rpm"), "Torque": ("torque", "N.m"), "RadialForce": ("force", "N"),
              "BearingTemperature": ("temp", "degC")}


async def run_modbus(plant: dict, asset: str = "M1", duration: float = 0.0, epoch_ns: int | None = None,
                     port: int | None = None):
    from pymodbus.datastore import ModbusDeviceContext, ModbusSequentialDataBlock, ModbusServerContext
    from pymodbus.server import ModbusTcpServer
    cfg = plant["assets"][asset]["controller"]
    scn = Scenario(plant, asset, next(iter(plant["assets"][asset]["points"])))
    dev = ModbusDeviceContext(hr=ModbusSequentialDataBlock(0, [0] * (N_REGISTERS + 2)))
    ctx = ModbusServerContext(devices={cfg.get("unit_id", 1): dev}, single=False)
    host = os.environ.get("PDM_BIND_HOST", cfg.get("host", "0.0.0.0"))      # 0.0.0.0 in Docker
    server = ModbusTcpServer(ctx, address=(host, port or int(os.environ.get("PDM_MODBUS_PORT", cfg["port"]))))
    task = asyncio.create_task(server.serve_forever())
    proc = M1Process()
    epoch = (epoch_ns or time.time_ns()) / 1e9
    dt = 1.0 / cfg.get("update_hz", 10)
    t_start = time.monotonic(); k = 0
    try:
        while not duration or time.monotonic() - t_start < duration:
            vals = proc.update(scn.context(max(0.0, time.time() - epoch)), dt)
            dev.setValues(3, 0, encode(vals))
            k += 1
            await asyncio.sleep(max(0.0, t_start + k * dt - time.monotonic()))
    finally:
        await server.shutdown()
        task.cancel()


async def build_opcua(plant: dict, asset: str = "M2", endpoint: str | None = None):
    """Create (not start) the OPC UA server and return (server, {name: node})."""
    from asyncua import Server, ua
    cfg = plant["assets"][asset]["controller"]
    server = Server()
    await server.init()
    server.set_endpoint(endpoint or os.environ.get("PDM_OPCUA_BIND", cfg["endpoint"]))
    server.set_server_name(f"PDM virtual plant {asset} drive")
    if cfg.get("security", "none") == "basic256sha256_sign_encrypt":
        await server.load_certificate(str(ROOT / cfg["certificate"]))
        await server.load_private_key(str(ROOT / cfg["private_key"]))
        server.set_security_policy([ua.SecurityPolicyType.Basic256Sha256_SignAndEncrypt])
    else:
        server.set_security_policy([ua.SecurityPolicyType.NoSecurity])
    idx = await server.register_namespace(OPCUA_NS)
    plant_f = await server.nodes.objects.add_folder(idx, "Plant")
    line = await plant_f.add_folder(idx, "Line1")
    m = await line.add_object(idx, asset)
    drive = await m.add_object(idx, "Drive")
    nodes = {}
    for name, (_, unit) in OPCUA_VARS.items():
        v = await drive.add_variable(idx, name, 0.0, varianttype=ua.VariantType.Double)
        await v.add_property(idx, "EngineeringUnit", unit)
        nodes[name] = v
    return server, nodes


async def run_opcua(plant: dict, asset: str = "M2", duration: float = 0.0, epoch_ns: int | None = None,
                    endpoint: str | None = None):
    cfg = plant["assets"][asset]["controller"]
    scn = Scenario(plant, asset, next(iter(plant["assets"][asset]["points"])))
    server, nodes = await build_opcua(plant, asset, endpoint)
    epoch = (epoch_ns or time.time_ns()) / 1e9
    dt = 1.0 / cfg.get("update_hz", 10)
    async with server:
        t_start = time.monotonic(); k = 0
        while not duration or time.monotonic() - t_start < duration:
            ctx = scn.context(max(0.0, time.time() - epoch))
            for name, (key, _) in OPCUA_VARS.items():
                await nodes[name].write_value(float(ctx.get(key, float("nan"))))
            k += 1
            await asyncio.sleep(max(0.0, t_start + k * dt - time.monotonic()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", required=True, choices=["M1", "M2"])
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--epoch-ns", type=int, default=None)
    ap.add_argument("--plant", default=None)
    a = ap.parse_args()
    plant = load_plant(a.plant) if a.plant else load_plant()
    fn = run_modbus if plant["assets"][a.asset]["controller"]["protocol"] == "modbus_tcp" else run_opcua
    asyncio.run(fn(plant, a.asset, a.duration, a.epoch_ns))


if __name__ == "__main__":
    main()
