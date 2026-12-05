"""
Raspberry Pi Zero 2 W Edge Node Configuration.
Edit SERVER_HOST to your laptop's IP on the phone hotspot (or pass --server on CLI).
"""

from __future__ import annotations

import os
from pathlib import Path


# Laptop Compute Server WebSocket URL (override with --server or SG_SERVER_URL env var)
SERVER_HOST = os.getenv("SG_SERVER_HOST", "192.168.43.100")
SERVER_PORT = int(os.getenv("SG_SERVER_PORT", "8000"))
SERVER_WS_URL = os.getenv("SG_SERVER_URL", f"ws://{SERVER_HOST}:{SERVER_PORT}/ws/pi")

# Camera Module 3 (Sony IMX708) Settings
# Use "pi_cam3_standard" (66° HFOV) or "pi_cam3_wide" (102° HFOV)
CAMERA_PROFILE = os.getenv("SG_CAMERA_PROFILE", "pi_cam3_standard")
CAPTURE_WIDTH = 640
CAPTURE_HEIGHT = 480
SENSOR_BINNED_SIZE = (2304, 1296)  # 2x2 full-FOV hardware binned mode (fast, low RAM)
ROTATE_90_CW = True                # Matches portrait mounting from original app.py
JPEG_QUALITY = 70                  # ~25-35 KB/frame for <12ms Wi-Fi transfer
TARGET_FPS = 25
AF_MODE = "continuous"             # "continuous" (fast PDAF) | "hyperfocal" (locked ~2m..inf)
HYPERFOCAL_LENS_POS = 0.5          # Diopters (1/2m = 0.5D) when AF_MODE == "hyperfocal"
ENABLE_HDR = True                  # IMX708 sensor HDR for indoor -> bright sunlight transitions

# HC-SR04 Ultrasonic Sensor Wiring (BCM numbering — matches original pi_sensor_server.py)
TRIG_PIN = 23                      # Pin 16
ECHO_PIN = 24                      # Pin 18 (via 1kΩ / 2kΩ voltage divider to 3.3V!)
ULTRASONIC_HZ = 25.0
ULTRASONIC_MAX_CM = 380.0

# On-Pi Autonomous Offline Reflex (fires locally <45ms even if Wi-Fi drops!)
REFLEX_CRITICAL_CM = 70.0
REFLEX_CLOSING_MPS = 1.25
REFLEX_CLOSING_DIST_CM = 140.0
REFLEX_COOLDOWN_S = 0.75

# Optional GPIO Haptic Motor / Piezo Buzzer (set to None if using earphones only)
HAPTIC_GPIO_PIN = None             # e.g., 18 (PWM capable)

# Audio Output on Pi (Bluetooth / USB earphones)
ENABLE_PI_AUDIO = True
TTS_SPEED_WPM = 195                # Brisk, clear guidance pace for espeak-ng
EARCONS_CACHE_DIR = Path(__file__).resolve().parent / "earcons_cache"
