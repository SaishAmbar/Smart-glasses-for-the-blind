"""
NeuroLens — Ultrasonic WebSocket Server
Runs on Raspberry Pi. Reads HC-SR04 and broadcasts distance to browser clients.

Wiring:
  VCC  → Pi 5V (Pin 2)
  GND  → Pi GND (Pin 6)
  TRIG → GPIO 23 (Pin 16)
  ECHO → voltage divider → GPIO 24 (Pin 18)
        (1kΩ from ECHO to GPIO24, 2kΩ from GPIO24 to GND)
"""

import asyncio
import json
import time
import threading

TRIG_PIN = 23
ECHO_PIN = 24
PORT = 8765
POLL_HZ = 20

try:
    import RPi.GPIO as GPIO
    ON_PI = True
except ImportError:
    ON_PI = False
    print("[Sensor] RPi.GPIO not found — running in simulation mode (returns 150cm)")

try:
    import websockets
except ImportError:
    raise SystemExit("Run: pip install websockets")


class UltrasonicReader:
    def __init__(self):
        self._distance = 200.0
        self._history = [200.0, 200.0, 200.0]  # rolling median buffer
        self._lock = threading.Lock()

        if ON_PI:
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(TRIG_PIN, GPIO.OUT)
            GPIO.setup(ECHO_PIN, GPIO.IN)

    def _read_once(self):
        if not ON_PI:
            return 150.0  # simulation

        GPIO.output(TRIG_PIN, False)
        time.sleep(0.002)
        GPIO.output(TRIG_PIN, True)
        time.sleep(0.00001)
        GPIO.output(TRIG_PIN, False)

        deadline = time.time() + 0.04
        while GPIO.input(ECHO_PIN) == 0:
            if time.time() > deadline:
                return 400.0

        pulse_start = time.time()
        deadline = time.time() + 0.04
        while GPIO.input(ECHO_PIN) == 1:
            if time.time() > deadline:
                return 400.0

        return min((time.time() - pulse_start) * 17150, 400.0)

    def start(self):
        def loop():
            interval = 1.0 / POLL_HZ
            while True:
                raw = self._read_once()
                self._history.pop(0)
                self._history.append(raw)
                median = sorted(self._history)[1]
                with self._lock:
                    self._distance = median
                time.sleep(interval)

        t = threading.Thread(target=loop, daemon=True)
        t.start()

    @property
    def distance_cm(self):
        with self._lock:
            return self._distance

    def cleanup(self):
        if ON_PI:
            GPIO.cleanup()


reader = UltrasonicReader()
connected_clients = set()


async def handler(websocket):
    connected_clients.add(websocket)
    print(f"[Sensor] Client connected ({len(connected_clients)} total)")
    try:
        async for _ in websocket:
            pass  # we only send, never receive
    finally:
        connected_clients.discard(websocket)
        print(f"[Sensor] Client disconnected ({len(connected_clients)} total)")


async def broadcast_loop():
    while True:
        if connected_clients:
            msg = json.dumps({"distance_cm": round(reader.distance_cm, 1)})
            await asyncio.gather(
                *[ws.send(msg) for ws in list(connected_clients)],
                return_exceptions=True
            )
        await asyncio.sleep(1 / POLL_HZ)


async def main():
    reader.start()
    print(f"[Sensor] WebSocket server starting on ws://0.0.0.0:{PORT}")
    async with websockets.serve(handler, "0.0.0.0", PORT):
        await broadcast_loop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    finally:
        reader.cleanup()
