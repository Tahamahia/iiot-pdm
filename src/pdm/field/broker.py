"""Native MQTT broker for runs and tests without Docker: amqtt (pure Python, installed in .venv).

Listens on 127.0.0.1 only; anonymous access (local loopback). The deployed broker is Eclipse
Mosquitto 2 with password authentication (docker-compose.yml, docker/mosquitto/).

Usage:  python -m pdm.field.broker [--port 1883]
"""
from __future__ import annotations

import argparse
import asyncio
import logging


async def serve(port: int = 1883, stop: asyncio.Event | None = None):
    from amqtt.broker import Broker
    logging.getLogger("amqtt").setLevel(logging.WARNING)
    b = Broker({"listeners": {"default": {"type": "tcp", "bind": f"127.0.0.1:{port}", "max_connections": 200}},
                "plugins": {"amqtt.plugins.authentication.AnonymousAuthPlugin": {"allow_anonymous": True}}})
    await b.start()
    try:
        await (stop.wait() if stop else asyncio.Event().wait())
    finally:
        await b.shutdown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=1883)
    a = ap.parse_args()
    asyncio.run(serve(a.port))


if __name__ == "__main__":
    main()
