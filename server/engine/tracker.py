"""
Ego-Motion-Compensated Multi-Object Tracker & Time-to-Collision (TTC) Engine.

Key accident-prevention capabilities:
  1. Sparse optical flow background ego-motion estimation so wearer head turns do NOT
     falsely trigger "MOVING" alerts on stationary chairs/walls.
  2. Dual-cue Time-to-Collision (TTC):
       - Scale looming: TTC_scale = h / (dh/dt) — catches head-on approaching cars
         even when their 2D center (cx, cy) barely shifts!
       - Depth closing: TTC_depth = Z / (-dZ/dt) — metric depth rate of change.
  3. Collision-cone trajectory projection: distinguishes a parked car on the side from
     a vehicle approaching head-on or crossing from left/right into the wearer's path.
  4. True ultrasonic + metric depth + FOV-calibrated pinhole distance fusion (fixing the
     v1 bug where ultrasonic distance was overwritten!).
  5. 1-frame confirmation for vehicles so fast cars have ZERO artificial confirmation lag.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from server.config import (
    CLASS_SPECS,
    CameraProfile,
    ContextProfile,
    ObjectCategory,
)
from server.vision.depth_estimator import DepthAnalysis, SonarCalibratedDepthEstimator
from server.vision.detector import Detection
from server.vision.traffic_light import classify_traffic_light


@dataclass
class EgoMotion:
    """Estimated camera self-motion between consecutive frames (pixels/sec & scale/sec)."""

    dx_px_s: float = 0.0
    dy_px_s: float = 0.0
    scale_rate: float = 0.0
    is_rapid_head_turn: bool = False


class EgoMotionEstimator:
    """
    Estimates global camera pan/tilt/zoom from background Shi-Tomasi corners outside
    dynamic object bounding boxes using Lucas-Kanade optical flow.
    """

    def __init__(self, width: int = 160, height: int = 120):
        self._w = width
        self._h = height
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_ts: Optional[float] = None

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_ts = None

    def update(
        self,
        frame_bgr: Optional[np.ndarray],
        detections: List[Detection],
        frame_w: int,
        frame_h: int,
        ts: float,
    ) -> EgoMotion:
        if frame_bgr is None or frame_bgr.size == 0 or frame_w <= 0 or frame_h <= 0:
            return EgoMotion()

        gray = cv2.cvtColor(cv2.resize(frame_bgr, (self._w, self._h)), cv2.COLOR_BGR2GRAY)
        if self._prev_gray is None or self._prev_ts is None:
            self._prev_gray = gray
            self._prev_ts = ts
            return EgoMotion()

        dt = max(ts - self._prev_ts, 1e-3)
        if dt > 0.5:
            # Long pause — reset flow baseline
            self._prev_gray = gray
            self._prev_ts = ts
            return EgoMotion()

        # Mask out dynamic object boxes so flow measures true background camera motion
        mask = np.full((self._h, self._w), 255, dtype=np.uint8)
        sx = self._w / float(frame_w)
        sy = self._h / float(frame_h)
        for det in detections:
            if det.category in (ObjectCategory.VEHICLE_FAST, ObjectCategory.VEHICLE_LIGHT, ObjectCategory.LIVING):
                x, y, bw, bh = det.bbox
                x1 = max(0, int(x * sx))
                y1 = max(0, int(y * sy))
                x2 = min(self._w, int((x + bw) * sx))
                y2 = min(self._h, int((y + bh) * sy))
                mask[y1:y2, x1:x2] = 0

        pts = cv2.goodFeaturesToTrack(
            self._prev_gray, maxCorners=60, qualityLevel=0.05, minDistance=10, mask=mask
        )
        ego = EgoMotion()
        if pts is not None and len(pts) >= 6:
            nxt, status, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, pts, None)
            if nxt is not None and status is not None:
                good_prev = pts[status.flatten() == 1].reshape(-1, 2)
                good_next = nxt[status.flatten() == 1].reshape(-1, 2)
                if len(good_prev) >= 5:
                    flow = good_next - good_prev
                    med_dx = float(np.median(flow[:, 0])) / sx  # scale back to full-frame pixels
                    med_dy = float(np.median(flow[:, 1])) / sy
                    ego.dx_px_s = med_dx / dt
                    ego.dy_px_s = med_dy / dt

                    # Detect rapid head turn (> 22% of frame width per second)
                    ego.is_rapid_head_turn = abs(ego.dx_px_s) > (frame_w * 0.22) or abs(ego.dy_px_s) > (frame_h * 0.22)

                    # Radial expansion rate around frame center estimates walking forward loom
                    c_prev = good_prev - np.array([self._w * 0.5, self._h * 0.5])
                    c_next = good_next - np.array([self._w * 0.5, self._h * 0.5])
                    r_prev = np.linalg.norm(c_prev, axis=1)
                    r_next = np.linalg.norm(c_next, axis=1)
                    valid_r = r_prev > 12.0
                    if np.sum(valid_r) >= 5:
                        ratios = (r_next[valid_r] - r_prev[valid_r]) / r_prev[valid_r]
                        ego.scale_rate = float(np.clip(np.median(ratios) / dt, -0.5, 0.8))

        self._prev_gray = gray
        self._prev_ts = ts
        return ego


@dataclass
class TrackedObject:
    """Temporally tracked object with metric distance, kinematics, and collision prediction."""

    track_id: int
    class_name: str
    spoken_name: str
    category: ObjectCategory
    bbox: Tuple[float, float, float, float]   # (x, y, w, h)
    confidence: float
    center_x: float
    center_y: float
    area_ratio: float
    is_truncated: bool

    # Smoothed ego-compensated kinematics
    vx_px_s: float = 0.0
    vy_px_s: float = 0.0
    vh_px_s: float = 0.0
    scale_rate: float = 0.0                   # (dh/dt) / h  (positive = looming closer)

    # Fused distance & closing speed
    distance_m: float = 5.0
    distance_source: str = "pinhole"          # ultrasonic | depth_calibrated | depth_est | pinhole
    closing_speed_mps: float = 0.0            # positive = getting closer

    # Time-to-Collision
    ttc_scale_s: Optional[float] = None
    ttc_depth_s: Optional[float] = None
    ttc_s: Optional[float] = None

    # Semantic motion & path intersection
    is_moving: bool = False
    is_approaching: bool = False
    predicted_corridor_hit: bool = False
    direction: str = "CENTER"                 # LEFT | CENTER | RIGHT
    stereo_pan: float = 0.0                   # -1.0 (full left) .. +1.0 (full right)
    traffic_light_state: Optional[str] = None

    # Track lifecycle
    frames_seen: int = 1
    frames_missed: int = 0
    is_confirmed: bool = False
    last_ts: float = 0.0


class MultiObjectTracker:
    """Tracks detections across frames with ego-motion compensation and collision-cone TTC."""

    def __init__(self, hold_frames: int = 8):
        self._tracks: Dict[int, TrackedObject] = {}
        self._next_id = 1
        self._hold_frames = hold_frames
        self._ego = EgoMotionEstimator()

    def reset(self) -> None:
        self._tracks.clear()
        self._ego.reset()

    def update(
        self,
        detections: List[Detection],
        frame_w: int,
        frame_h: int,
        camera: CameraProfile,
        context_profile: ContextProfile,
        ts: float,
        frame_bgr: Optional[np.ndarray] = None,
        depth: Optional[DepthAnalysis] = None,
        ultrasonic_cm: Optional[float] = None,
        ego_override: Optional[EgoMotion] = None,
    ) -> Tuple[List[TrackedObject], EgoMotion]:
        """Associate detections, update kinematics, compute fused distances and TTC."""
        ego = (
            ego_override
            if ego_override is not None
            else self._ego.update(frame_bgr, detections, frame_w, frame_h, ts)
        )

        track_list = list(self._tracks.values())
        matched_tracks = set()
        matched_dets = set()

        if track_list and detections:
            cost_mat = np.full((len(track_list), len(detections)), 1e6, dtype=np.float32)
            diag = math.hypot(frame_w, frame_h)
            for ti, trk in enumerate(track_list):
                dt = max(ts - trk.last_ts, 1e-3)
                pred_cx = trk.center_x + (trk.vx_px_s + ego.dx_px_s) * min(dt, 0.25)
                pred_cy = trk.center_y + (trk.vy_px_s + ego.dy_px_s) * min(dt, 0.25)
                for di, det in enumerate(detections):
                    # Prefer matching within the same hazard category
                    if trk.category != det.category and trk.class_name != det.class_name:
                        continue
                    iou = self._iou(trk.bbox, det.bbox)
                    dist_norm = math.hypot(pred_cx - det.center_x, pred_cy - det.center_y) / max(diag, 1.0)
                    if iou > 0.12 or dist_norm < 0.18:
                        cost_mat[ti, di] = (1.0 - iou) * 0.65 + dist_norm * 1.5

            row_idx, col_idx = linear_sum_assignment(cost_mat)
            for ti, di in zip(row_idx, col_idx):
                if cost_mat[ti, di] < 1.15:
                    matched_tracks.add(ti)
                    matched_dets.add(di)
                    self._update_track(
                        track_list[ti],
                        detections[di],
                        frame_w,
                        frame_h,
                        camera,
                        context_profile,
                        ts,
                        ego,
                        frame_bgr,
                        depth,
                        ultrasonic_cm,
                    )

        # Spawn new tracks for unmatched detections
        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            trk = self._create_track(
                det, frame_w, frame_h, camera, context_profile, ts, frame_bgr, depth, ultrasonic_cm
            )
            self._tracks[trk.track_id] = trk

        # Age unmatched tracks and prune expired ones
        to_delete: List[int] = []
        for ti, trk in enumerate(track_list):
            if ti not in matched_tracks:
                trk.frames_missed += 1
                # Drop unconfirmed or stale tracks fast so phantom alerts never linger
                max_hold = 3 if trk.category in (ObjectCategory.VEHICLE_FAST, ObjectCategory.VEHICLE_LIGHT) else self._hold_frames
                if not trk.is_confirmed or trk.frames_missed > max_hold:
                    to_delete.append(trk.track_id)

        for tid in to_delete:
            self._tracks.pop(tid, None)

        confirmed = [t for t in self._tracks.values() if t.is_confirmed and t.frames_missed <= 2]
        return confirmed, ego

    def _create_track(
        self,
        det: Detection,
        frame_w: int,
        frame_h: int,
        camera: CameraProfile,
        profile: ContextProfile,
        ts: float,
        frame_bgr: Optional[np.ndarray],
        depth: Optional[DepthAnalysis],
        ultrasonic_cm: Optional[float],
    ) -> TrackedObject:
        dist_m, dist_src = self._fuse_distance(det, frame_w, frame_h, camera, depth, ultrasonic_cm)
        direction, pan = self._direction_and_pan(det.center_x, frame_w, camera.is_mirrored)

        is_vehicle = det.category in (ObjectCategory.VEHICLE_FAST, ObjectCategory.VEHICLE_LIGHT)
        confirm_needed = profile.confirm_frames_vehicle if is_vehicle else profile.confirm_frames_static
        # Vehicles with strong confidence OR very close large obstacles confirm immediately (1 frame)
        instant_confirm = (is_vehicle and det.confidence >= 0.35) or det.area_ratio >= 0.22
        is_confirmed = instant_confirm or (1 >= confirm_needed)

        tl_state = None
        if det.class_name == "traffic light" and profile.enable_traffic_lights and frame_bgr is not None:
            tl_state, _ = classify_traffic_light(frame_bgr, det.bbox)

        tid = self._next_id
        self._next_id += 1
        return TrackedObject(
            track_id=tid,
            class_name=det.class_name,
            spoken_name=det.spoken_name,
            category=det.category,
            bbox=det.bbox,
            confidence=det.confidence,
            center_x=det.center_x,
            center_y=det.center_y,
            area_ratio=det.area_ratio,
            is_truncated=det.is_truncated,
            distance_m=dist_m,
            distance_source=dist_src,
            direction=direction,
            stereo_pan=pan,
            traffic_light_state=tl_state,
            frames_seen=1,
            frames_missed=0,
            is_confirmed=is_confirmed,
            last_ts=ts,
        )

    def _update_track(
        self,
        trk: TrackedObject,
        det: Detection,
        frame_w: int,
        frame_h: int,
        camera: CameraProfile,
        profile: ContextProfile,
        ts: float,
        ego: EgoMotion,
        frame_bgr: Optional[np.ndarray],
        depth: Optional[DepthAnalysis],
        ultrasonic_cm: Optional[float],
    ) -> None:
        dt = max(ts - trk.last_ts, 1e-3)
        prev_h = max(trk.bbox[3], 1.0)
        new_h = max(det.bbox[3], 1.0)
        prev_dist = trk.distance_m

        new_dist, dist_src = self._fuse_distance(det, frame_w, frame_h, camera, depth, ultrasonic_cm)

        # Ego-compensated pixel velocities
        raw_vx = (det.center_x - trk.center_x) / dt - ego.dx_px_s
        raw_vy = (det.center_y - trk.center_y) / dt - ego.dy_px_s
        raw_vh = (new_h - prev_h) / dt
        raw_scale_rate = ((new_h - prev_h) / prev_h) / dt - ego.scale_rate
        raw_closing_mps = (prev_dist - new_dist) / dt

        # Exponential smoothing (responsive alpha=0.48 so sudden car acceleration shows fast)
        alpha = 0.48 if trk.frames_seen > 1 else 0.75
        trk.vx_px_s = alpha * raw_vx + (1.0 - alpha) * trk.vx_px_s
        trk.vy_px_s = alpha * raw_vy + (1.0 - alpha) * trk.vy_px_s
        trk.vh_px_s = alpha * raw_vh + (1.0 - alpha) * trk.vh_px_s
        trk.scale_rate = alpha * raw_scale_rate + (1.0 - alpha) * trk.scale_rate
        # Smooth distance gently while keeping ultrasonic ultra-responsive
        d_alpha = 0.65 if dist_src == "ultrasonic" else 0.45
        trk.distance_m = d_alpha * new_dist + (1.0 - d_alpha) * prev_dist
        trk.distance_source = dist_src
        trk.closing_speed_mps = alpha * raw_closing_mps + (1.0 - alpha) * trk.closing_speed_mps

        trk.bbox = det.bbox
        trk.class_name = det.class_name
        trk.spoken_name = det.spoken_name
        trk.category = det.category
        trk.confidence = det.confidence
        trk.center_x = det.center_x
        trk.center_y = det.center_y
        trk.area_ratio = det.area_ratio
        trk.is_truncated = det.is_truncated
        trk.frames_seen += 1
        trk.frames_missed = 0
        trk.last_ts = ts

        trk.direction, trk.stereo_pan = self._direction_and_pan(det.center_x, frame_w, camera.is_mirrored)

        is_vehicle = trk.category in (ObjectCategory.VEHICLE_FAST, ObjectCategory.VEHICLE_LIGHT)
        confirm_needed = profile.confirm_frames_vehicle if is_vehicle else profile.confirm_frames_static
        if trk.frames_seen >= confirm_needed:
            trk.is_confirmed = True

        # Traffic light color update
        if det.class_name == "traffic light" and profile.enable_traffic_lights and frame_bgr is not None:
            state, conf = classify_traffic_light(frame_bgr, det.bbox)
            if state != "UNKNOWN" and conf >= 0.35:
                trk.traffic_light_state = state

        # Dual Time-to-Collision (TTC)
        # 1. Scale-looming TTC = 1 / scale_rate (works even for head-on cars!)
        trk.ttc_scale_s = None
        if trk.scale_rate > 0.08 and not det.is_truncated:
            ttc_sc = 1.0 / trk.scale_rate
            if 0.1 <= ttc_sc <= 15.0:
                trk.ttc_scale_s = round(ttc_sc, 2)

        # 2. Metric depth closing TTC = distance / closing_speed
        trk.ttc_depth_s = None
        if trk.closing_speed_mps > 0.45:
            ttc_dp = trk.distance_m / trk.closing_speed_mps
            if 0.1 <= ttc_dp <= 15.0:
                trk.ttc_depth_s = round(ttc_dp, 2)

        # Combine conservatively: require real approach signal and reject rapid head-turn noise
        candidates = [v for v in (trk.ttc_scale_s, trk.ttc_depth_s) if v is not None]
        if candidates and not ego.is_rapid_head_turn:
            trk.ttc_s = min(candidates)
        elif trk.ttc_depth_s is not None and trk.distance_source == "ultrasonic":
            trk.ttc_s = trk.ttc_depth_s
        else:
            trk.ttc_s = None

        # Determine true semantic motion (suppressing head-turn artifacts)
        lateral_speed_norm = math.hypot(trk.vx_px_s, trk.vy_px_s) / max(frame_w, 1.0)
        if ego.is_rapid_head_turn:
            trk.is_moving = trk.scale_rate > 0.25 or trk.closing_speed_mps > 2.2
        else:
            trk.is_moving = (
                lateral_speed_norm > 0.06
                or abs(trk.scale_rate) > 0.12
                or abs(trk.closing_speed_mps) > 0.85
            )

        trk.is_approaching = (
            (trk.ttc_s is not None and trk.ttc_s <= 6.5)
            or trk.scale_rate > 0.14
            or trk.closing_speed_mps > 1.0
        )

        # Collision-cone trajectory projection over the next 3.0 seconds
        trk.predicted_corridor_hit = self._predict_corridor_intersection(trk, frame_w, horizon_s=3.0)

    def _fuse_distance(
        self,
        det: Detection,
        frame_w: int,
        frame_h: int,
        camera: CameraProfile,
        depth: Optional[DepthAnalysis],
        ultrasonic_cm: Optional[float],
    ) -> Tuple[float, str]:
        """
        Priority-ordered sensor fusion (NEVER overwrites valid ultrasonic):
          1. Ultrasonic HC-SR04 when object overlaps the central 15° beam cone & is valid.
          2. Sonar-calibrated neural depth map (Depth Anything V2 Small).
          3. Uncalibrated neural depth map blended with pinhole geometry.
          4. Dual-dimension pinhole model (using true Camera Module 3 HFOV).
        """
        # 1. Ultrasonic beam fusion (center 28%–72% of horizontal frame)
        if ultrasonic_cm is not None and 5.0 < ultrasonic_cm <= 360.0:
            x, y, bw, bh = det.bbox
            box_covers_center = (x <= frame_w * 0.56) and ((x + bw) >= frame_w * 0.44)
            center_near_mid = (frame_w * 0.30) <= det.center_x <= (frame_w * 0.70)
            if (center_near_mid or box_covers_center) and det.area_ratio >= 0.025:
                sonar_m = ultrasonic_cm / 100.0
                # Sanity guard: if pinhole/depth says a tiny distant car is 18m away while
                # a wall/hand is right at 0.5m, only bind sonar to foreground-sized boxes
                pinhole_m = self._pinhole_distance_m(det, frame_h, camera)
                if sonar_m <= 1.2 or abs(sonar_m - pinhole_m) < max(2.2, pinhole_m * 0.85):
                    return round(sonar_m, 2), "ultrasonic"

        # 2. Metric / relative neural depth map
        if depth is not None and depth.depth_map_m is not None:
            d_map = SonarCalibratedDepthEstimator.sample_box_distance_m(
                depth.depth_map_m, det.bbox, frame_w, frame_h
            )
            if d_map is not None:
                if depth.is_sonar_calibrated:
                    return round(d_map, 2), "depth_calibrated"
                # Blend uncalibrated depth with pinhole for stability
                pinhole_m = self._pinhole_distance_m(det, frame_h, camera)
                blended = 0.6 * d_map + 0.4 * pinhole_m
                return round(blended, 2), "depth_est"

        # 3. Calibrated pinhole camera model
        return round(self._pinhole_distance_m(det, frame_h, camera), 2), "pinhole"

    @staticmethod
    def _pinhole_distance_m(det: Detection, frame_h: int, camera: CameraProfile) -> float:
        spec = CLASS_SPECS.get(det.class_name)
        focal = camera.focal_length_px(frame_h)
        _, _, bw, bh = det.bbox
        if spec is not None and bh > 2.0:
            # If vertically truncated (cut off by top/bottom frame edge), fall back to width if available
            if det.is_truncated and bw > 2.0:
                dist_w = (spec.width_cm * focal) / bw
                dist_h = (spec.height_cm * focal) / bh
                dist_cm = min(dist_w, dist_h)
            else:
                dist_cm = (spec.height_cm * focal) / bh
            return float(np.clip(dist_cm / 100.0, 0.25, 35.0))
        ratio = bh / max(frame_h, 1.0)
        return float(np.clip((1.0 - ratio) * 5.0, 0.4, 15.0))

    @staticmethod
    def _direction_and_pan(center_x: float, frame_w: int, is_mirrored: bool) -> Tuple[str, float]:
        norm_x = center_x / max(frame_w, 1.0)
        if is_mirrored:
            norm_x = 1.0 - norm_x
        pan = float(np.clip((norm_x - 0.5) * 2.0, -1.0, 1.0))
        if norm_x < 0.33:
            direction = "LEFT"
        elif norm_x > 0.67:
            direction = "RIGHT"
        else:
            direction = "CENTER"
        return direction, round(pan, 2)

    @staticmethod
    def _predict_corridor_intersection(trk: TrackedObject, frame_w: int, horizon_s: float = 3.0) -> bool:
        """
        Check if an object is already in or projected to enter the central walking corridor
        [0.24W, 0.76W] within `horizon_s` seconds.
        """
        corridor_l = frame_w * 0.24
        corridor_r = frame_w * 0.76
        x, _, bw, _ = trk.bbox

        # Already overlapping corridor
        if (x + bw) >= corridor_l and x <= corridor_r:
            return True

        # Only moving/approaching objects outside the corridor can project into it
        if not trk.is_moving and not trk.is_approaching:
            return False

        for step in (0.5, 1.0, 1.5, 2.0, 3.0):
            if step > horizon_s:
                break
            fut_cx = trk.center_x + trk.vx_px_s * step
            fut_half_w = (bw * 0.5) * max(1.0, 1.0 + max(0.0, trk.scale_rate) * step)
            if (fut_cx + fut_half_w) >= corridor_l and (fut_cx - fut_half_w) <= corridor_r:
                return True
        return False

    @staticmethod
    def _iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        ix1 = max(ax, bx)
        iy1 = max(ay, by)
        ix2 = min(ax + aw, bx + bw)
        iy2 = min(ay + ah, by + bh)
        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0.0:
            return 0.0
        union = aw * ah + bw * bh - inter
        return inter / max(union, 1e-6)
