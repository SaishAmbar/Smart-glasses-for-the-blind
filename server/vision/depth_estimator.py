"""
Sonar-Calibrated Monocular Depth Estimator (Depth Anything V2 Small + HC-SR04 Fusion).

Provides:
  1. Calibrated metric depth map (meters) by anchoring relative inverse depth to the
     Pi's HC-SR04 ultrasonic sensor in real time.
  2. 5-sector walkable corridor analysis (Far-Left, Left, Center, Right, Far-Right)
     for accurate directional steering ("step left" / "step right").
  3. Unlabeled obstacle & overhang detection (walls, glass paired with sonar, pillars,
     tree branches) that COCO object detectors cannot see.
  4. Floor drop-off / step-down / curb hazard detection in the lower walking band.

Designed to run asynchronously on a dedicated worker thread so it adds ZERO latency
to the 30-60 FPS object detection critical path.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import logging
import threading
import time
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from server.config import ServerConfig

logger = logging.getLogger("smart_glasses.depth")


@dataclass
class DepthAnalysis:
    """Outputs of a single depth & geometric corridor analysis pass."""

    depth_map_m: Optional[np.ndarray] = None        # HxW float32 metric depth (m)
    is_neural: bool = False
    is_sonar_calibrated: bool = False
    scale_factor: float = 1.0
    sector_min_dist_m: List[float] = field(default_factory=lambda: [4.0, 4.0, 4.0, 4.0, 4.0])
    recommended_corridor: str = "CENTER"            # LEFT | CENTER | RIGHT | STOP
    unlabeled_obstacle: Optional[Dict] = None       # Wall / pillar / overhang not in YOLO
    dropoff_hazard: Optional[Dict] = None           # Sudden step-down / curb / stairs
    median_scene_depth_m: float = 4.0
    far_fraction: float = 0.25                      # Fraction of scene > 8m (outdoor cue)
    timestamp: float = 0.0
    inference_ms: float = 0.0


class SonarCalibratedDepthEstimator:
    """
    Runs Depth Anything V2 Small (when available) calibrated by live ultrasonic readings,
    with a graceful zero-crash flat-wall/texture fallback when neural weights are offline.
    """

    def __init__(self, cfg: ServerConfig, auto_load_neural: bool = True):
        self.cfg = cfg
        self.device = cfg.resolved_device()
        self._processor = None
        self._model = None
        self._neural_ready = False

        # Robust rolling scale anchor: Z_m = scale_factor / max(rel_inv_depth, eps)
        self._scale_anchors: Deque[float] = deque(maxlen=15)
        self._scale_factor: float = 3.2  # reasonable uncalibrated indoor/outdoor prior
        self._calibrated = False

        # Temporal persistence guards for non-YOLO structural hazards
        self._wall_streak = 0
        self._dropoff_streak = 0

        # Async worker state (latest-frame-only, never stalls detector)
        self._lock = threading.Lock()
        self._pending_frame: Optional[np.ndarray] = None
        self._pending_sonar_cm: Optional[float] = None
        self._latest_analysis = DepthAnalysis()
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

        if auto_load_neural and cfg.enable_depth_model:
            # Load neural depth model on a background thread so server boots immediately
            threading.Thread(target=self._try_load_neural, daemon=True, name="depth-loader").start()

    def _try_load_neural(self) -> None:
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            logger.info("Loading Depth Anything V2 Small (%s) on %s...", self.cfg.depth_model_id, self.device)
            processor = AutoImageProcessor.from_pretrained(self.cfg.depth_model_id)
            model = AutoModelForDepthEstimation.from_pretrained(self.cfg.depth_model_id)
            model.eval()
            if self.device == "cuda":
                model = model.to("cuda").half()
            else:
                model = model.to("cpu")

            self._processor = processor
            self._model = model
            self._neural_ready = True
            logger.info("Depth Anything V2 Small ready on %s", self.device)
        except Exception as exc:
            logger.warning(
                "Neural depth model unavailable (%s). Running ultrasonic + geometric corridor fallback.",
                exc,
            )
            self._neural_ready = False

    def start_async(self) -> None:
        """Start background depth worker thread."""
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._worker_loop, daemon=True, name="depth-worker"
        )
        self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=1.5)

    def submit_frame(self, frame_bgr: np.ndarray, ultrasonic_cm: Optional[float]) -> None:
        """Non-blocking overwrite of the latest frame for async depth inference."""
        with self._lock:
            self._pending_frame = frame_bgr
            self._pending_sonar_cm = ultrasonic_cm

    def get_latest(self) -> DepthAnalysis:
        """Return the most recent completed DepthAnalysis without blocking."""
        with self._lock:
            return self._latest_analysis

    def _worker_loop(self) -> None:
        min_period = 1.0 / max(self.cfg.depth_target_hz, 1.0)
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            with self._lock:
                frame = self._pending_frame
                sonar_cm = self._pending_sonar_cm
                self._pending_frame = None

            if frame is not None:
                try:
                    analysis = self.analyze_sync(frame, sonar_cm)
                    with self._lock:
                        self._latest_analysis = analysis
                except Exception as exc:
                    logger.debug("Depth worker error: %s", exc)

            elapsed = time.perf_counter() - t0
            sleep_s = min_period - elapsed
            if sleep_s > 0.002:
                self._stop_event.wait(sleep_s)

    def analyze_sync(
        self,
        frame_bgr: np.ndarray,
        ultrasonic_cm: Optional[float] = None,
    ) -> DepthAnalysis:
        """Synchronous depth estimation + ultrasonic scale anchoring + corridor/drop-off analysis."""
        t0 = time.perf_counter()
        if frame_bgr is None or frame_bgr.size == 0:
            return DepthAnalysis(timestamp=time.time())

        if self._neural_ready and self._model is not None:
            rel_inv_depth = self._infer_neural_relative_depth(frame_bgr)
            depth_m = self.calibrate_relative_depth(rel_inv_depth, ultrasonic_cm)
            analysis = self.analyze_metric_depth_map(depth_m, ultrasonic_cm, is_neural=True)
        else:
            analysis = self._geometric_fallback(frame_bgr, ultrasonic_cm)

        analysis.timestamp = time.time()
        analysis.inference_ms = (time.perf_counter() - t0) * 1000.0
        return analysis

    def _infer_neural_relative_depth(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Run Depth Anything V2 Small and return normalized positive inverse depth [H_small, W_small]."""
        import torch
        from PIL import Image

        # Downscale input for low-latency depth estimation (aspect preserved)
        h, w = frame_bgr.shape[:2]
        target_w = 320 if self.device == "cuda" else 224
        target_h = max(128, int(round(h * (target_w / max(w, 1)))))
        small_rgb = cv2.cvtColor(cv2.resize(frame_bgr, (target_w, target_h)), cv2.COLOR_BGR2RGB)

        inputs = self._processor(images=Image.fromarray(small_rgb), return_tensors="pt")
        if self.device == "cuda":
            inputs = {k: v.to("cuda").half() for k, v in inputs.items()}
        else:
            inputs = {k: v.to("cpu") for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)
            pred = outputs.predicted_depth  # [1, H', W']

        depth_rel = pred.squeeze().float().cpu().numpy()
        # Shift & normalize into strictly positive inverse-depth space (higher = closer)
        d_min = float(np.percentile(depth_rel, 2))
        d_max = float(np.percentile(depth_rel, 98))
        span = max(d_max - d_min, 1e-3)
        norm = np.clip((depth_rel - d_min) / span, 0.05, 1.5)
        return norm.astype(np.float32)

    def calibrate_relative_depth(
        self,
        rel_inv_depth: np.ndarray,
        ultrasonic_cm: Optional[float],
    ) -> np.ndarray:
        """
        Anchor relative inverse depth to metric meters using HC-SR04 center beam reading.

        rel_inv_depth: higher value = closer object.
        metric depth Z (m) = scale_factor / rel_inv_depth
        """
        h, w = rel_inv_depth.shape[:2]
        if (
            ultrasonic_cm is not None
            and 25.0 <= ultrasonic_cm <= self.cfg.ultrasonic_max_valid_cm
        ):
            # Central 15-degree HC-SR04 cone corresponds roughly to middle 22% width, 35%-65% height
            y1, y2 = int(h * 0.35), int(h * 0.65)
            x1, x2 = int(w * 0.39), int(w * 0.61)
            patch = rel_inv_depth[y1:y2, x1:x2]
            if patch.size > 0:
                med = float(np.median(patch))
                iqr = float(np.percentile(patch, 75) - np.percentile(patch, 25))
                # Only update calibration anchor when center patch is reasonably coherent
                if med > 0.08 and (iqr / max(med, 1e-4)) < 0.45:
                    sonar_m = ultrasonic_cm / 100.0
                    k_sample = sonar_m * med
                    if 0.2 <= k_sample <= 25.0:
                        self._scale_anchors.append(k_sample)
                        self._scale_factor = float(np.median(list(self._scale_anchors)))
                        self._calibrated = True

        depth_m = self._scale_factor / np.maximum(rel_inv_depth, 0.05)
        return np.clip(depth_m, 0.15, 35.0).astype(np.float32)

    def analyze_metric_depth_map(
        self,
        depth_m: np.ndarray,
        ultrasonic_cm: Optional[float] = None,
        is_neural: bool = True,
    ) -> DepthAnalysis:
        """Extract 5-sector free corridor, unlabeled walls/overhangs, and floor drop-offs."""
        h, w = depth_m.shape[:2]

        # 1. 5-sector walkable band (25%–80% height: head-level to knee-level)
        walk_band = depth_m[int(h * 0.25) : int(h * 0.80), :]
        sector_w = max(w // 5, 1)
        sector_mins: List[float] = []
        for s in range(5):
            sx1 = s * sector_w
            sx2 = w if s == 4 else (s + 1) * sector_w
            patch = walk_band[:, sx1:sx2]
            # 12th percentile avoids single noisy outlier pixels while catching real close obstacles
            sector_mins.append(float(np.percentile(patch, 12)) if patch.size else 4.0)

        # Fuse ultrasonic directly into the center sector if valid and closer
        if ultrasonic_cm is not None and 5.0 < ultrasonic_cm <= self.cfg.ultrasonic_max_valid_cm:
            sonar_m = ultrasonic_cm / 100.0
            sector_mins[2] = min(sector_mins[2], sonar_m)

        recommended = self._pick_recommended_corridor(sector_mins)

        # 2. Unlabeled close obstacle / wall / overhang in central walking corridor
        unlabeled: Optional[Dict] = None
        center_dist = sector_mins[2]
        head_band = depth_m[int(h * 0.12) : int(h * 0.38), int(w * 0.30) : int(w * 0.70)]
        head_min = float(np.percentile(head_band, 12)) if head_band.size else 4.0

        if head_min < 1.15 and head_min < (center_dist - 0.35):
            unlabeled = {
                "class_name": "overhang",
                "spoken_name": "low overhang",
                "distance_m": head_min,
                "direction": "CENTER",
                "source": "depth_calibrated" if self._calibrated else "depth_est",
            }
        elif center_dist < 1.35:
            # Check if surface spans across most of the center-left-right width -> wall
            is_wall_wide = sector_mins[1] < 1.6 and sector_mins[3] < 1.6
            unlabeled = {
                "class_name": "wall" if is_wall_wide else "obstacle",
                "spoken_name": "wall" if is_wall_wide else "obstacle",
                "distance_m": center_dist,
                "direction": "CENTER",
                "source": "ultrasonic"
                if (ultrasonic_cm is not None and abs(center_dist - ultrasonic_cm / 100.0) < 0.15)
                else ("depth_calibrated" if self._calibrated else "depth_est"),
            }

        # 3. Drop-off / step-down / curb detection in lower floor band (68%–95% height)
        dropoff = self._detect_floor_dropoff(depth_m)

        # 4. Scene depth distribution for Home vs. Outdoor context cues
        median_depth = float(np.median(depth_m))
        far_fraction = float(np.mean(depth_m > 8.0))

        return DepthAnalysis(
            depth_map_m=depth_m,
            is_neural=is_neural,
            is_sonar_calibrated=self._calibrated,
            scale_factor=self._scale_factor,
            sector_min_dist_m=sector_mins,
            recommended_corridor=recommended,
            unlabeled_obstacle=unlabeled,
            dropoff_hazard=dropoff,
            median_scene_depth_m=median_depth,
            far_fraction=far_fraction,
        )

    def _detect_floor_dropoff(self, depth_m: np.ndarray) -> Optional[Dict]:
        """
        Detect sudden step-down / curb / stair drop-off in the immediate floor ahead.

        Walking on flat ground shows smoothly increasing depth as you scan upward from
        the bottom of the frame. A drop-off/curb/staircase edge produces a sharp positive
        jump in depth across a horizontal strip across the central floor band.
        """
        h, w = depth_m.shape[:2]
        floor_roi = depth_m[int(h * 0.68) : int(h * 0.94), int(w * 0.25) : int(w * 0.75)]
        if floor_roi.shape[0] < 8 or floor_roi.shape[1] < 8:
            self._dropoff_streak = 0
            return None

        # Row-wise median depth profile from top of floor ROI (further) to bottom (closer)
        row_profile = np.median(floor_roi, axis=1)
        # Normal ground: depth increases monotonically going UP (lower row index).
        # Step-down creates a localized abrupt jump > 0.75m over a short vertical span
        # while the near floor right in front of the user is within 0.8–2.4m.
        near_floor_m = float(np.median(row_profile[-3:]))
        if near_floor_m > 2.6 or near_floor_m < 0.45:
            self._dropoff_streak = 0
            return None

        # Look for a steep upward depth jump (diff between row i-3 and row i)
        step_jumps = row_profile[:-3] - row_profile[3:]
        max_jump = float(np.max(step_jumps)) if step_jumps.size else 0.0
        # Also verify horizontal consistency (not a single chair leg)
        jump_row = int(np.argmax(step_jumps)) if step_jumps.size else 0
        row_std = float(np.std(floor_roi[jump_row])) if jump_row < floor_roi.shape[0] else 99.0

        if max_jump >= 0.85 and row_std < 0.65:
            self._dropoff_streak += 1
        else:
            self._dropoff_streak = 0

        if self._dropoff_streak >= 2:
            return {
                "class_name": "step_down",
                "spoken_name": "step down",
                "distance_m": round(near_floor_m, 2),
                "jump_m": round(max_jump, 2),
                "direction": "CENTER",
            }
        return None

    def _geometric_fallback(
        self,
        frame_bgr: np.ndarray,
        ultrasonic_cm: Optional[float],
    ) -> DepthAnalysis:
        """
        Fast (<2ms) fallback when neural depth weights aren't loaded yet.
        Uses ultrasonic distance + multi-frame featureless-wall texture check so
        blank walls and close obstacles are still caught safely.
        """
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(cv2.resize(frame_bgr, (96, 72)), cv2.COLOR_BGR2GRAY)

        # Sample walkable center region (25%-85% height, 25%-75% width)
        roi = gray[18:61, 24:72]
        avg_lum = float(np.mean(roi))
        unlabeled: Optional[Dict] = None
        sector_mins = [4.0, 4.0, 4.0, 4.0, 4.0]

        has_sonar = ultrasonic_cm is not None and 5.0 < ultrasonic_cm <= self.cfg.ultrasonic_max_valid_cm
        if has_sonar:
            sector_mins[2] = ultrasonic_cm / 100.0

        # Check for featureless blank wall (guarding against dark/covered lens or blown-out sky)
        if 22.0 < avg_lum < 242.0:
            gx = np.abs(np.diff(roi.astype(np.float32), axis=1))
            gy = np.abs(np.diff(roi.astype(np.float32), axis=0))
            flat_frac = 0.5 * (float(np.mean(gx < 3.5)) + float(np.mean(gy < 3.5)))
            if flat_frac > 0.965:
                self._wall_streak += 1
            else:
                self._wall_streak = 0
        else:
            self._wall_streak = 0

        if has_sonar and ultrasonic_cm <= self.cfg.ultrasonic_warning_cm:
            unlabeled = {
                "class_name": "wall" if self._wall_streak >= 3 else "obstacle",
                "spoken_name": "wall" if self._wall_streak >= 3 else "obstacle",
                "distance_m": ultrasonic_cm / 100.0,
                "direction": "CENTER",
                "source": "ultrasonic",
            }
        elif self._wall_streak >= 4:
            unlabeled = {
                "class_name": "wall",
                "spoken_name": "wall",
                "distance_m": (ultrasonic_cm / 100.0) if has_sonar else 1.55,
                "direction": "CENTER",
                "source": "ultrasonic" if has_sonar else "camera_texture",
            }

        # Estimate approximate openness from edge density in upper half
        upper = gray[:36, :]
        upper_edges = float(np.mean(cv2.Canny(upper, 40, 120) > 0))
        far_frac = 0.45 if (float(np.mean(upper)) > 155 and upper_edges < 0.05) else 0.20

        return DepthAnalysis(
            depth_map_m=None,
            is_neural=False,
            is_sonar_calibrated=has_sonar,
            scale_factor=self._scale_factor,
            sector_min_dist_m=sector_mins,
            recommended_corridor=self._pick_recommended_corridor(sector_mins),
            unlabeled_obstacle=unlabeled,
            dropoff_hazard=None,
            median_scene_depth_m=6.0 if far_frac > 0.35 else 3.0,
            far_fraction=far_frac,
        )

    @staticmethod
    def _pick_recommended_corridor(sector_mins: List[float]) -> str:
        """Choose the safest steering direction from 5 sector clearances."""
        if len(sector_mins) != 5:
            return "CENTER"
        left_clear = min(sector_mins[0], sector_mins[1])
        center_clear = sector_mins[2]
        right_clear = min(sector_mins[3], sector_mins[4])

        if center_clear >= 1.8:
            return "CENTER"
        if left_clear < 1.0 and right_clear < 1.0 and center_clear < 1.0:
            return "STOP"
        if left_clear >= right_clear and left_clear >= 1.1:
            return "LEFT"
        if right_clear > left_clear and right_clear >= 1.1:
            return "RIGHT"
        return "STOP"

    @staticmethod
    def sample_box_distance_m(
        depth_map_m: Optional[np.ndarray],
        bbox: Tuple[float, float, float, float],
        frame_w: int,
        frame_h: int,
    ) -> Optional[float]:
        """
        Sample robust metric distance for a detected bounding box from the depth map.
        Uses inner 50% core and 20th percentile to reject background bleed.
        """
        if depth_map_m is None or frame_w <= 0 or frame_h <= 0:
            return None
        dh, dw = depth_map_m.shape[:2]
        x, y, bw, bh = bbox

        # Inner 50% core of box
        cx1 = int(max(0, min(dw - 1, ((x + bw * 0.25) / frame_w) * dw)))
        cx2 = int(max(cx1 + 1, min(dw, ((x + bw * 0.75) / frame_w) * dw)))
        cy1 = int(max(0, min(dh - 1, ((y + bh * 0.25) / frame_h) * dh)))
        cy2 = int(max(cy1 + 1, min(dh, ((y + bh * 0.75) / frame_h) * dh)))

        patch = depth_map_m[cy1:cy2, cx1:cx2]
        if patch.size == 0:
            return None
        return float(np.percentile(patch, 20))
