"""
Raspberry Pi Zero 2 W — Unified Smart Glasses Edge Node.

Replaces BOTH old `app.py` (MJPEG Flask server) AND `pi_sensor_server.py` (separate WS)
with a single lightweight (<60MB RAM) daemon:
  1. Sub-45ms autonomous ultrasonic offline reflex (works even without Wi-Fi!).
  2. Hardware 2x2 binned full-FOV Camera Module 3 capture with zero-backlog ring buffer.
  3. Single persistent binary WebSocket to the Laptop GPU Compute Server over phone hotspot.
  4. Instant stereo-panned earphone earcons + preemptive directional voice guidance.

Usage on Raspberry Pi Zero 2 W:
  python3 -m pi_node.glasses_node --server ws://<LAPTOP_HOTSPOT_IP>:8000/ws/pi
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import struct
import time

from pi_node import config_pi
from pi_node.audio_haptics import SpatialAudioHaptics
from pi_node.camera_stream import LowLatencyPiCamera
from pi_node.ultrasonic_reflex import SonarReading, UltrasonicReflexSensor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("pi_node.main")


class SmartGlassesPiNode:
    """Orchestrates Pi Zero 2 W sensing, local reflex, streaming, and spatial audio output."""

    def __init__(self, server_ws_url: str, camera_profile: str):
        self.server_ws_url = server_ws_url
        self.camera_profile = camera_profile
        self._connected_to_server = False

        self.audio = SpatialAudioHaptics(enabled=config_pi.ENABLE_PI_AUDIO)
        self.sonar = UltrasonicReflexSensor(on_local_reflex=self._handle_local_reflex)
        self.camera = LowLatencyPiCamera()

    def _handle_local_reflex(self, reading: SonarReading) -> None:
        """
        Fires IMMEDIATELY (<45ms) on Pi whenever HC-SR04 detects <70cm or fast closing speed.
        Works 100% offline if Wi-Fi drops, and guarantees face-level collision protection.
        """
        dist_m = (reading.distance_cm or 0.0) / 100.0
        logger.warning(
            "LOCAL REFLEX TRIGGERED: %.1f cm (closing %.2f m/s, server_online=%s)",
            reading.distance_cm or 0.0,
            reading.closing_mps,
            self._connected_to_server,
        )
        speech = "Stop! Obstacle very close" if not self._connected_to_server else "Stop!"
        self.audio.dispatch_alert(
            earcon="danger_stop",
            pan=0.0,
            speech=speech if dist_m <= 0.70 else "",
            preempt=True,
            haptic_pattern="urgent_double",
        )

    async def run(self) -> None:
        import websockets

        self.sonar.start()
        self.camera.start()
        logger.info("Pi Zero 2 W node started -> connecting to %s", self.server_ws_url)

        try:
            while True:
                try:
                    async with websockets.connect(
                        self.server_ws_url,
                        max_size=2 * 1024 * 1024,
                        ping_interval=10,
                        ping_timeout=5,
                        compression=None,  # JPEG is already compressed — disable deflate CPU overhead!
                    ) as ws:
                        self._connected_to_server = True
                        logger.info("Connected to compute server: %s", self.server_ws_url)
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "hello",
                                    "camera_profile": self.camera_profile,
                                    "device": "raspberry_pi_zero_2_w",
                                }
                            )
                        )
                        send_task = asyncio.create_task(self._send_frames_loop(ws))
                        recv_task = asyncio.create_task(self._recv_alerts_loop(ws))
                        done, pending = await asyncio.wait(
                            [send_task, recv_task],
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for task in pending:
                            task.cancel()
                        for task in done:
                            if task.exception():
                                raise task.exception()
                except Exception as exc:
                    self._connected_to_server = False
                    logger.warning("Server link lost (%s) — offline sonar reflex remains ACTIVE. Retrying in 2s...", exc)
                    await asyncio.sleep(2.0)
        finally:
            self.camera.stop()
            self.sonar.stop()

    async def _send_frames_loop(self, ws) -> None:
        """Pull newest frame from ring buffer and send with synced ultrasonic header."""
        loop = asyncio.get_running_loop()
        while True:
            item = await loop.run_in_executor(None, self.camera.get_latest_frame, 0.25)
            if item is None:
                continue
            jpeg_bytes, ts_ms, seq = item
            sonar = self.sonar.get_reading()
            header = json.dumps(
                {
                    "seq": seq,
                    "ts_ms": round(ts_ms, 1),
                    "ultrasonic_cm": sonar.distance_cm if sonar.valid else None,
                    "closing_mps": sonar.closing_mps if sonar.valid else 0.0,
                }
            ).encode("utf-8")
            packet = struct.pack(">I", len(header)) + header + jpeg_bytes
            await ws.send(packet)

    async def _recv_alerts_loop(self, ws) -> None:
        """Receive prioritized spatial alert commands from GPU server and play in earphones."""
        async for msg in ws:
            if not isinstance(msg, str):
                continue
            try:
                data = json.loads(msg)
                if data.get("type") == "alert":
                    self.audio.dispatch_alert(
                        earcon=data.get("earcon", "obstacle_near"),
                        pan=float(data.get("pan", 0.0)),
                        speech=data.get("speech", ""),
                        preempt=bool(data.get("preempt", False)),
                        haptic_pattern=data.get("haptic_pattern", "none"),
                    )
            except Exception as exc:
                logger.debug("Bad alert packet: %s", exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Smart Glasses v2 — Raspberry Pi Zero 2 W Node")
    parser.add_argument("--server", default=config_pi.SERVER_WS_URL, help="Compute server WS URL, e.g. ws://192.168.43.100:8000/ws/pi")
    parser.add_argument("--camera-profile", default=config_pi.CAMERA_PROFILE, choices=["pi_cam3_standard", "pi_cam3_wide"])
    parser.add_argument("--no-rotate", action="store_true", help="Disable 90° clockwise rotation if camera is mounted landscape")
    args = parser.parse_args()

    if args.no_rotate:
        config_pi.ROTATE_90_CW = False

    node = SmartGlassesPiNode(server_ws_url=args.server, camera_profile=args.camera_profile)
    asyncio.run(node.run())


if __name__ == "__main__":
    main()
