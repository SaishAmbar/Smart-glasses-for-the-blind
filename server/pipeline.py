"""
Real-Time Multi-Threaded Pipeline Orchestrator.

Critical path (every frame, target ~15-25ms on GPU):
  Frame + Synced Sonar -> HeavyObjectDetector -> Ego-Compensated Tracker & TTC
  -> ContextEngine -> ThreatEngine -> Preemptive AlertScheduler

Background async threads (0ms blocking on critical path):
  - Depth Anything V2 Small + Ultrasonic scale calibration (~10-15 Hz)
  - Visual Scene Classifier (~3 Hz)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import threading
import time
from typing import Any, Deque, Dict, Optional, Tuple

import cv2
import numpy as np

from server.audio.generate_earcons import ensure_earcons
from server.config import (
    AlertPriority,
    CAMERA_PROFILES,
    EnvironmentContext,
    ObjectCategory,
    ServerConfig,
)
from server.engine.alert_scheduler import AlertCommand, AlertScheduler
from server.engine.context_engine import ContextEngine
from server.engine.threat_engine import FrameAssessment, ThreatEngine
from server.engine.tracker import MultiObjectTracker
from server.vision.depth_estimator import DepthAnalysis, SonarCalibratedDepthEstimator
from server.vision.detector import HeavyObjectDetector
from server.vision.scene_classifier import SceneClassifier
from server.vision.segmenter import SegmentationAnalysis, SemanticSegmenter

logger = logging.getLogger("smart_glasses.pipeline")


@dataclass
class PipelineOutput:
    """Processed frame telemetry, optional alert command, and annotated HUD image."""

    assessment: FrameAssessment
    alert: Optional[AlertCommand]
    annotated_bgr: Optional[np.ndarray]
    metrics: Dict[str, Any]


class NavigationPipeline:
    """Coordinates all vision models, sensor fusion, tracking, context, and alerting."""

    def __init__(self, cfg: ServerConfig, auto_load_depth: bool = True, auto_load_segmenter: bool = True):
        self.cfg = cfg
        ensure_earcons()

        self._lock = threading.Lock()
        self.detector = HeavyObjectDetector(cfg)
        self.depth_estimator = SonarCalibratedDepthEstimator(cfg, auto_load_neural=auto_load_depth)
        self.segmenter = SemanticSegmenter(cfg, auto_load=auto_load_segmenter)
        self.scene_classifier = SceneClassifier(cfg)
        self.context_engine = ContextEngine()
        self.tracker = MultiObjectTracker()
        self.threat_engine = ThreatEngine(
            ultrasonic_critical_cm=cfg.ultrasonic_critical_cm,
            ultrasonic_warning_cm=cfg.ultrasonic_warning_cm,
        )
        self.scheduler = AlertScheduler()

        self.show_depth_overlay: bool = False
        self.overlay_mode: str = "none"  # "none" | "depth" | "segmentation"
        self._fps_times: Deque[float] = deque(maxlen=30)
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self.depth_estimator.start_async()
        self.segmenter.start_async()
        self.scene_classifier.start_async()
        self._started = True

    def stop(self) -> None:
        self.depth_estimator.stop()
        self.segmenter.stop()
        self.scene_classifier.stop()
        self._started = False

    def set_camera_profile(self, profile_name: str) -> bool:
        if profile_name not in CAMERA_PROFILES:
            return False
        with self._lock:
            self.cfg.camera_profile = profile_name
            self.tracker.reset()
        logger.info("Switched camera profile to %s (HFOV=%.1f°)", profile_name, CAMERA_PROFILES[profile_name].hfov_deg)
        return True

    def set_context_override(self, mode: Optional[str]) -> bool:
        with self._lock:
            if not mode or mode.upper() == "AUTO":
                self.context_engine.set_manual_override(None)
                return True
            try:
                ctx = EnvironmentContext(mode.upper())
                self.context_engine.set_manual_override(ctx)
                return True
            except ValueError:
                return False

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        ultrasonic_cm: Optional[float] = None,
        ultrasonic_closing_mps: float = 0.0,
        capture_ts_ms: Optional[float] = None,
        render_hud: bool = True,
    ) -> PipelineOutput:
        """Process one BGR frame with synchronized ultrasonic telemetry."""
        t_start = time.perf_counter()
        now = time.time()
        h_img, w_img = frame_bgr.shape[:2]

        # 1. Submit latest frame to async depth, SegFormer & scene workers (zero blocking)
        camera_now = self.cfg.active_camera()
        self.depth_estimator.submit_frame(frame_bgr, ultrasonic_cm)
        depth: DepthAnalysis = self.depth_estimator.get_latest()
        self.segmenter.submit_frame(frame_bgr, depth, ultrasonic_cm, is_mirrored=camera_now.is_mirrored)
        self.scene_classifier.submit_frame(frame_bgr)

        # 2. Fetch latest completed SegFormer & scene results
        seg: SegmentationAnalysis = self.segmenter.get_latest()
        scene = self.scene_classifier.get_latest()

        # 3. Critical path: heavy object detection
        active_ctx_profile = self.context_engine.update(
            detections=[], scene=scene, depth=depth, segmentation=seg, has_moving_vehicle=False, now=now
        ).profile
        base_conf = min(active_ctx_profile.min_conf_vehicle, active_ctx_profile.min_conf_static)
        detections, detect_ms = self.detector.detect(frame_bgr, base_conf=base_conf)

        # 4. Ego-motion-compensated multi-object tracking + sonar/depth fusion + dual TTC
        t_trk = time.perf_counter()
        with self._lock:
            camera = self.cfg.active_camera()
            tracks, ego = self.tracker.update(
                detections=detections,
                frame_w=w_img,
                frame_h=h_img,
                camera=camera,
                context_profile=active_ctx_profile,
                ts=now,
                frame_bgr=frame_bgr,
                depth=depth,
                ultrasonic_cm=ultrasonic_cm,
            )

            # 5. Update environment context with detected objects, moving vehicles & SegFormer surfaces
            has_moving_vehicle = any(
                t.category in (ObjectCategory.VEHICLE_FAST, ObjectCategory.VEHICLE_LIGHT)
                and (t.is_moving or t.is_approaching)
                for t in tracks
            )
            context_state = self.context_engine.update(
                detections=detections,
                scene=scene,
                depth=depth,
                segmentation=seg,
                has_moving_vehicle=has_moving_vehicle,
                now=now,
            )

            # 6. Context-adaptive threat evaluation (YOLO + Depth + SegFormer footpath/structural labels)
            assessment = self.threat_engine.evaluate(
                tracks=tracks,
                context_state=context_state,
                depth=depth,
                ultrasonic_cm=ultrasonic_cm,
                ultrasonic_closing_mps=ultrasonic_closing_mps,
                segmentation=seg,
            )

            # 7. Preemptive 3-tier spatial audio alert scheduling
            alert = self.scheduler.schedule(assessment, now=now)
        track_ms = (time.perf_counter() - t_trk) * 1000.0

        # Compute live FPS & end-to-end latency
        self._fps_times.append(now)
        fps = 0.0
        if len(self._fps_times) >= 2:
            span = self._fps_times[-1] - self._fps_times[0]
            if span > 0:
                fps = (len(self._fps_times) - 1) / span

        total_ms = (time.perf_counter() - t_start) * 1000.0
        net_ms = None
        if capture_ts_ms is not None and capture_ts_ms > 0:
            diff_ms = (now * 1000.0) - capture_ts_ms
            if 0.0 <= diff_ms <= 5000.0:
                net_ms = round(diff_ms, 1)

        metrics = {
            "fps": round(fps, 1),
            "detect_ms": round(detect_ms, 1),
            "track_ms": round(track_ms, 1),
            "depth_ms": round(depth.inference_ms, 1),
            "depth_neural": depth.is_neural,
            "depth_calibrated": depth.is_sonar_calibrated,
            "seg_ms": round(seg.inference_ms, 1),
            "seg_ready": seg.is_ready,
            "total_ms": round(total_ms, 1),
            "e2e_ms": net_ms,
            "device": self.detector.device,
            "model": self.detector.model_label,
            "backend": self.detector.backend,
            "camera_profile": camera.name,
            "camera_hfov": camera.hfov_deg,
            "head_turn": ego.is_rapid_head_turn,
            "resolution": f"{w_img}x{h_img}",
        }

        annotated = None
        if render_hud:
            annotated = self._render_hud(frame_bgr, assessment, depth, seg, metrics)

        return PipelineOutput(
            assessment=assessment,
            alert=alert,
            annotated_bgr=annotated,
            metrics=metrics,
        )

    def serialize_telemetry(self, output: PipelineOutput) -> Dict[str, Any]:
        """Convert PipelineOutput into a compact JSON-serializable telemetry dict."""
        a = output.assessment
        p = a.primary_threat
        return {
            "type": "telemetry",
            "context": {
                "mode": a.context.context.value,
                "label": a.context.profile.display_name,
                "confidence": a.context.confidence,
                "manual_override": a.context.manual_override.value if a.context.manual_override else "AUTO",
                "evidence": a.context.evidence,
                "surface_under_feet": a.surface_under_feet,
                "road_adjacent_side": a.road_adjacent_side,
                "footpath_side": a.footpath_side,
            },
            "alert_zone": a.alert_zone,
            "alert_priority": int(a.alert_priority),
            "recommended_corridor": a.recommended_corridor,
            "sector_clearances_m": a.sector_clearances_m,
            "traffic_light": a.traffic_light_state,
            "ultrasonic_cm": round(a.ultrasonic_cm, 1) if a.ultrasonic_cm is not None else None,
            "primary_threat": self._threat_to_dict(p) if p else None,
            "threats": [self._threat_to_dict(t) for t in a.threats[:10]],
            "alert": output.alert.to_dict() if output.alert else None,
            "metrics": output.metrics,
        }

    @staticmethod
    def _threat_to_dict(t) -> Dict[str, Any]:
        return {
            "id": t.threat_id,
            "class": t.spoken_name,
            "raw_class": t.class_name,
            "category": t.category.value,
            "priority": int(t.priority),
            "zone": t.zone,
            "distance_m": t.distance_m,
            "distance_source": t.distance_source,
            "direction": t.direction,
            "pan": t.stereo_pan,
            "danger_score": t.danger_score,
            "ttc_s": t.ttc_s,
            "is_moving": t.is_moving,
            "is_approaching": t.is_approaching,
            "guidance": t.guidance_text,
            "confidence": round(t.confidence, 2),
            "traffic_light_state": t.traffic_light_state,
        }

    def _render_hud(
        self,
        frame_bgr: np.ndarray,
        assessment: FrameAssessment,
        depth: DepthAnalysis,
        seg: SegmentationAnalysis,
        metrics: Dict[str, Any],
    ) -> np.ndarray:
        """Draw low-overhead tactical HUD overlay onto a copy of the frame."""
        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]

        active_overlay = self.overlay_mode
        if active_overlay == "none" and self.show_depth_overlay:
            active_overlay = "depth"

        # Optional Depth Heatmap or SegFormer Footpath/Structure Overlay
        if active_overlay == "depth" and depth.depth_map_m is not None:
            inv = np.clip(1.0 / np.maximum(depth.depth_map_m, 0.2), 0.0, 2.0)
            norm = (inv / 2.0 * 255.0).astype(np.uint8)
            heat = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
            heat_full = cv2.resize(heat, (w, h))
            canvas = cv2.addWeighted(canvas, 0.58, heat_full, 0.42, 0.0)
        elif active_overlay == "segmentation" and seg.label_map is not None:
            seg_bgr = SemanticSegmenter.colorize_mask(seg.label_map, w, h)
            canvas = cv2.addWeighted(canvas, 0.56, seg_bgr, 0.44, 0.0)

        zone_colors = {
            "CRITICAL": (55, 55, 255),     # Vivid Red (BGR)
            "WARNING": (0, 185, 255),      # Amber
            "CAUTION": (255, 195, 45),     # Cyan-Blue
            "INFO": (235, 175, 90),        # Soft Blue
            "SAFE": (120, 240, 80),        # Neon Green
        }

        # Draw tracked threats
        for idx, t in enumerate(assessment.threats):
            if t.bbox is None:
                continue
            x, y, bw, bh = [int(v) for v in t.bbox]
            color = zone_colors.get(t.zone, (120, 240, 80))
            thickness = 3 if idx == 0 else 2
            cv2.rectangle(canvas, (x, y), (x + bw, y + bh), color, thickness)

            # Build compact tag
            parts = [t.spoken_name.upper(), f"{t.distance_m:.1f}m"]
            if t.ttc_s is not None:
                parts.append(f"TTC {t.ttc_s:.1f}s")
            elif t.is_moving:
                parts.append("MOV")
            if t.traffic_light_state:
                parts.append(t.traffic_light_state)
            label = " | ".join(parts)

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ly = max(th + 8, y - 6)
            cv2.rectangle(canvas, (x, ly - th - 6), (x + tw + 10, ly + 2), (18, 20, 26), -1)
            cv2.rectangle(canvas, (x, ly - th - 6), (x + tw + 10, ly + 2), color, 1)
            cv2.putText(canvas, label, (x + 5, ly - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        # Draw 5-sector walkable corridor bar at bottom
        bar_h = 26
        bar_y = h - bar_h - 8
        sec_w = w // 5
        sec_names = ["FL", "L", "CENTER", "R", "FR"]
        for s in range(5):
            sx1 = s * sec_w + 4
            sx2 = (w - 4) if s == 4 else (s + 1) * sec_w - 4
            dist_s = assessment.sector_clearances_m[s] if s < len(assessment.sector_clearances_m) else 4.0
            if dist_s < 0.9:
                scol = (45, 45, 235)
            elif dist_s < 1.8:
                scol = (0, 175, 245)
            else:
                scol = (70, 210, 95)
            overlay = canvas.copy()
            cv2.rectangle(overlay, (sx1, bar_y), (sx2, bar_y + bar_h), scol, -1)
            cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0.0, canvas)
            cv2.rectangle(canvas, (sx1, bar_y), (sx2, bar_y + bar_h), scol, 1)
            txt = f"{sec_names[s]} {dist_s:.1f}m"
            cv2.putText(canvas, txt, (sx1 + 6, bar_y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 245, 250), 1, cv2.LINE_AA)

        # Top context & surface banners
        ctx_color = (50, 75, 250) if assessment.context.context == EnvironmentContext.ROAD_TRAFFIC else (
            (0, 185, 245) if assessment.context.context == EnvironmentContext.OUTDOOR_WALKWAY else (90, 225, 130)
        )
        cv2.rectangle(canvas, (8, 8), (245, 36), (18, 20, 26), -1)
        cv2.rectangle(canvas, (8, 8), (245, 36), ctx_color, 1)
        cv2.putText(
            canvas,
            f"MODE: {assessment.context.profile.display_name.upper()}",
            (16, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            ctx_color,
            1,
            cv2.LINE_AA,
        )

        surf = assessment.surface_under_feet
        if surf and surf != "UNKNOWN":
            surf_col = (50, 70, 255) if surf == "ROAD" else ((80, 235, 110) if surf == "FOOTPATH" else (240, 205, 80))
            cv2.rectangle(canvas, (8, 42), (245, 68), (18, 20, 26), -1)
            cv2.rectangle(canvas, (8, 42), (245, 68), surf_col, 1)
            adj = f" (ROAD {assessment.road_adjacent_side})" if assessment.road_adjacent_side else ""
            cv2.putText(
                canvas,
                f"SURFACE: {surf.replace('_', ' ')}{adj}",
                (16, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                surf_col,
                1,
                cv2.LINE_AA,
            )

        # Red border flash on CRITICAL alert
        if assessment.alert_priority == AlertPriority.CRITICAL:
            cv2.rectangle(canvas, (3, 3), (w - 4, h - 4), (45, 45, 255), 4)

        return canvas
