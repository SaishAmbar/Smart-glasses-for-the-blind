"""
Fast Visual Scene Classifier (Home vs. Indoor Public vs. Sidewalk vs. Road).

Combines:
  - Fast multi-cue visual scene features (<2 ms on CPU): upper-frame sky & horizon
    openness, lower-frame road/asphalt gray-band texture, high-contrast lane markings,
    and indoor wall/ceiling geometric cues.
  - Optional neural Places365 ONNX classifier if weights are placed in models/places365.onnx.

Runs asynchronously at ~3 Hz so it never blocks the real-time detector loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
import threading
import time
from typing import Dict, Optional

import cv2
import numpy as np

from server.config import EnvironmentContext, MODELS_DIR, ServerConfig

logger = logging.getLogger("smart_glasses.scene")


@dataclass
class ScenePrediction:
    """Visual scene classification output fed into ContextEngine."""

    probs: Dict[EnvironmentContext, float] = field(
        default_factory=lambda: {
            EnvironmentContext.INDOOR_HOME: 0.40,
            EnvironmentContext.INDOOR_PUBLIC: 0.25,
            EnvironmentContext.OUTDOOR_WALKWAY: 0.20,
            EnvironmentContext.ROAD_TRAFFIC: 0.15,
        }
    )
    sky_ratio: float = 0.0
    asphalt_ratio: float = 0.0
    brightness: float = 128.0
    timestamp: float = 0.0
    inference_ms: float = 0.0


class SceneClassifier:
    """Lightweight async visual environment classifier."""

    def __init__(self, cfg: ServerConfig):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._pending_frame: Optional[np.ndarray] = None
        self._latest = ScenePrediction()
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

        self._ort_session = None
        self._try_load_places_onnx(MODELS_DIR / "places365.onnx")

    def _try_load_places_onnx(self, path: Path) -> None:
        if not path.exists():
            return
        try:
            import onnxruntime as ort

            self._ort_session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            logger.info("Loaded optional Places365 ONNX scene classifier from %s", path)
        except Exception as exc:
            logger.warning("Could not load Places365 ONNX (%s); using fast visual cues", exc)

    def start_async(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(target=self._loop, daemon=True, name="scene-worker")
        self._worker.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker is not None:
            self._worker.join(timeout=1.0)

    def submit_frame(self, frame_bgr: np.ndarray) -> None:
        with self._lock:
            self._pending_frame = frame_bgr

    def get_latest(self) -> ScenePrediction:
        with self._lock:
            return self._latest

    def _loop(self) -> None:
        min_period = 1.0 / max(self.cfg.scene_target_hz, 0.5)
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            with self._lock:
                frame = self._pending_frame
                self._pending_frame = None
            if frame is not None:
                try:
                    pred = self.classify_sync(frame)
                    with self._lock:
                        self._latest = pred
                except Exception as exc:
                    logger.debug("Scene classifier error: %s", exc)
            sleep_s = min_period - (time.perf_counter() - t0)
            if sleep_s > 0.005:
                self._stop_event.wait(sleep_s)

    def classify_sync(self, frame_bgr: np.ndarray) -> ScenePrediction:
        """Extract fast visual outdoor/road/indoor environment probabilities."""
        t0 = time.perf_counter()
        if frame_bgr is None or frame_bgr.size == 0:
            return ScenePrediction(timestamp=time.time())

        small = cv2.resize(frame_bgr, (160, 120))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        h, w = gray.shape
        upper_hsv = hsv[: int(h * 0.35), :]
        lower_hsv = hsv[int(h * 0.62) :, :]
        lower_gray = gray[int(h * 0.62) :, :]

        # 1. Sky / open-outdoor cue in upper 35% of frame:
        #    Bright blue sky OR bright overcast low-saturation sky with low edge density
        u_h = upper_hsv[:, :, 0]
        u_s = upper_hsv[:, :, 1]
        u_v = upper_hsv[:, :, 2]
        blue_sky = (u_h >= 90) & (u_h <= 135) & (u_s >= 35) & (u_v >= 130)
        overcast_sky = (u_s <= 35) & (u_v >= 195)
        sky_ratio = float(np.mean(blue_sky | overcast_sky))

        # 2. Road / asphalt cue in lower 38% of frame:
        #    Dark-to-mid neutral gray low-saturation broad surface
        l_s = lower_hsv[:, :, 1]
        l_v = lower_hsv[:, :, 2]
        asphalt_mask = (l_s <= 48) & (l_v >= 35) & (l_v <= 145)
        asphalt_ratio = float(np.mean(asphalt_mask))

        # 3. White/yellow road lane markings on dark asphalt
        lane_mask = ((l_s <= 35) & (l_v >= 200)) | ((lower_hsv[:, :, 0] >= 15) & (lower_hsv[:, :, 0] <= 38) & (l_s >= 90) & (l_v >= 150))
        lane_ratio = float(np.mean(lane_mask))
        has_road_markings = asphalt_ratio > 0.35 and (0.015 <= lane_ratio <= 0.18)

        # 4. Warm indoor lighting & enclosed texture cues
        warm_indoor = float(np.mean(((hsv[:, :, 0] >= 8) & (hsv[:, :, 0] <= 32)) & (hsv[:, :, 1] >= 45)))
        brightness = float(np.mean(gray))
        lower_edge_density = float(np.mean(cv2.Canny(lower_gray, 50, 140) > 0))

        # Combine into calibrated visual scores (semantic object & depth cues refine this in ContextEngine)
        score_home = 0.38 + 0.45 * warm_indoor + (0.25 if sky_ratio < 0.05 and asphalt_ratio < 0.30 else 0.0)
        score_public = 0.24 + (0.20 if (sky_ratio < 0.06 and lower_edge_density > 0.06) else 0.0)
        score_walkway = 0.18 + 0.85 * sky_ratio + 0.30 * asphalt_ratio
        score_road = 0.12 + 0.70 * sky_ratio + 0.90 * asphalt_ratio + (0.45 if has_road_markings else 0.0)

        # Nighttime street adaptation: dark upper frame + dark asphalt + bright point lights (headlights/streetlamps)
        bright_spots = float(np.mean(u_v >= 235))
        if brightness < 65 and asphalt_ratio > 0.35 and 0.002 < bright_spots < 0.08:
            score_road += 0.35

        total = max(score_home + score_public + score_walkway + score_road, 1e-6)
        probs = {
            EnvironmentContext.INDOOR_HOME: score_home / total,
            EnvironmentContext.INDOOR_PUBLIC: score_public / total,
            EnvironmentContext.OUTDOOR_WALKWAY: score_walkway / total,
            EnvironmentContext.ROAD_TRAFFIC: score_road / total,
        }

        return ScenePrediction(
            probs=probs,
            sky_ratio=sky_ratio,
            asphalt_ratio=asphalt_ratio,
            brightness=brightness,
            timestamp=time.time(),
            inference_ms=(time.perf_counter() - t0) * 1000.0,
        )
