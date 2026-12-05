"""
Low-Latency Raspberry Pi Camera Module 3 (IMX708) Capture & Zero-Backlog JPEG Encoder.

Key optimizations over v1 app.py:
  - Uses 2x2 hardware-binned full-FOV sensor mode (2304x1296 -> 640x480) instead of
    12MP raw readout, preserving 100% FOV while slashing Pi Zero 2 W CPU & RAM load.
  - Configures IMX708 fast PDAF or hyperfocal focus lock + HDR for indoor/road light shifts.
  - Uses simplejpeg (libjpeg-turbo) when installed, falling back to OpenCV imencode.
  - Maintains a 1-slot latest-frame ring buffer so stale frames are ALWAYS dropped.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional, Tuple

import numpy as np

from pi_node import config_pi

logger = logging.getLogger("pi_node.camera")

try:
    import simplejpeg
    HAS_SIMPLEJPEG = True
except ImportError:
    HAS_SIMPLEJPEG = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


class LowLatencyPiCamera:
    """Background capture loop keeping only the freshest JPEG frame ready for WebSocket send."""

    def __init__(self):
        self._picam2 = None
        self._cv_cap = None
        self._lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._latest_ts_ms: float = 0.0
        self._seq: int = 0
        self._frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._init_camera()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True, name="pi-camera")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._frame_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
        if self._picam2 is not None:
            try:
                self._picam2.stop()
                self._picam2.close()
            except Exception:
                pass
        if self._cv_cap is not None:
            self._cv_cap.release()

    def _init_camera(self) -> None:
        try:
            from picamera2 import Picamera2
            from libcamera import controls

            picam2 = Picamera2()
            # Full-FOV 2x2 binned sensor mode on Camera Module 3 (IMX708)
            sensor_size = config_pi.SENSOR_BINNED_SIZE
            config = picam2.create_video_configuration(
                main={"size": (config_pi.CAPTURE_WIDTH, config_pi.CAPTURE_HEIGHT), "format": "RGB888"},
                raw={"size": sensor_size},
                buffer_count=2,
            )
            picam2.configure(config)

            ctrl = {"FrameRate": float(config_pi.TARGET_FPS)}
            # Configure IMX708 autofocus for fast walking / approaching vehicles
            try:
                if config_pi.AF_MODE == "hyperfocal":
                    ctrl["AfMode"] = controls.AfModeEnum.Manual
                    ctrl["LensPosition"] = float(config_pi.HYPERFOCAL_LENS_POS)
                else:
                    ctrl["AfMode"] = controls.AfModeEnum.Continuous
                    ctrl["AfSpeed"] = controls.AfSpeedEnum.Fast
            except Exception:
                pass

            # Enable HDR if supported by IMX708 driver
            if config_pi.ENABLE_HDR:
                try:
                    ctrl["HdrMode"] = controls.HdrModeEnum.SingleExposure
                except Exception:
                    pass

            picam2.set_controls(ctrl)
            picam2.start()
            self._picam2 = picam2
            logger.info(
                "Picamera2 started (%dx%d from binned %s, AF=%s, encoder=%s)",
                config_pi.CAPTURE_WIDTH,
                config_pi.CAPTURE_HEIGHT,
                sensor_size,
                config_pi.AF_MODE,
                "simplejpeg" if HAS_SIMPLEJPEG else "cv2",
            )
            return
        except Exception as exc:
            logger.warning("Picamera2 unavailable (%s); falling back to OpenCV VideoCapture(0)", exc)

        if HAS_CV2:
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, config_pi.CAPTURE_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config_pi.CAPTURE_HEIGHT)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._cv_cap = cap
            logger.info("Fallback OpenCV camera started")
        else:
            raise RuntimeError("Neither Picamera2 nor OpenCV is available for camera capture")

    def get_latest_frame(self, timeout: float = 0.2) -> Optional[Tuple[bytes, float, int]]:
        """Wait for the newest JPEG frame. Returns (jpeg_bytes, capture_ts_ms, seq)."""
        if not self._frame_event.wait(timeout=timeout):
            return None
        self._frame_event.clear()
        with self._lock:
            if self._latest_jpeg is None:
                return None
            return self._latest_jpeg, self._latest_ts_ms, self._seq

    def _capture_loop(self) -> None:
        min_period = 1.0 / max(config_pi.TARGET_FPS, 5)
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            frame_rgb = None
            is_bgr = False

            if self._picam2 is not None:
                frame_rgb = self._picam2.capture_array("main")
            elif self._cv_cap is not None:
                ok, frame_bgr = self._cv_cap.read()
                if ok and frame_bgr is not None:
                    frame_rgb = frame_bgr
                    is_bgr = True

            if frame_rgb is None:
                time.sleep(0.02)
                continue

            ts_ms = time.time() * 1000.0

            # Rotate if Pi camera is mounted in portrait orientation
            if config_pi.ROTATE_90_CW and self._picam2 is not None:
                if HAS_CV2:
                    frame_rgb = cv2.rotate(frame_rgb, cv2.ROTATE_90_CLOCKWISE)
                else:
                    frame_rgb = np.rot90(frame_rgb, k=-1)

            jpeg_bytes = self._encode_jpeg(frame_rgb, is_bgr=is_bgr)
            if jpeg_bytes is not None:
                with self._lock:
                    self._latest_jpeg = jpeg_bytes
                    self._latest_ts_ms = ts_ms
                    self._seq += 1
                self._frame_event.set()

            sleep_s = min_period - (time.perf_counter() - t0)
            if sleep_s > 0.001:
                self._stop_event.wait(sleep_s)

    @staticmethod
    def _encode_jpeg(frame: np.ndarray, is_bgr: bool) -> Optional[bytes]:
        if HAS_SIMPLEJPEG:
            colorspace = "BGR" if is_bgr else "RGB"
            return simplejpeg.encode_jpeg(
                np.ascontiguousarray(frame),
                quality=config_pi.JPEG_QUALITY,
                colorspace=colorspace,
                fastdct=True,
            )
        if HAS_CV2:
            # Picamera2 RGB888 is already BGR-ordered on many versions; keep consistent with cv2.imencode
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, config_pi.JPEG_QUALITY])
            return buf.tobytes() if ok else None
        return None
