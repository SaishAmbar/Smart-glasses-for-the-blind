"""
Context-Aware Threat & Navigation Guidance Engine.

Combines:
  - Tracked objects with dual TTC and collision-cone trajectories
  - Raw ultrasonic reflex (highest priority — never overridden!)
  - Unlabeled depth obstacles (walls, pillars, low overhangs)
  - Floor drop-offs / stairs / curbs
  - Traffic light states
  - 5-sector free-space corridor verification (ensures "step left" / "step right"
    always guides the wearer into a genuinely clear direction!)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from server.config import (
    AlertPriority,
    CLASS_SPECS,
    EnvironmentContext,
    ObjectCategory,
)
from server.engine.context_engine import ContextState
from server.engine.tracker import TrackedObject
from server.vision.depth_estimator import DepthAnalysis
from server.vision.segmenter import SegmentationAnalysis, StructuralHazard


@dataclass
class ThreatItem:
    """Single prioritized hazard ready for HUD rendering and spatial audio alerting."""

    threat_id: str
    class_name: str
    spoken_name: str
    category: ObjectCategory
    priority: AlertPriority
    zone: str                         # CRITICAL | WARNING | CAUTION | INFO
    distance_m: float
    distance_source: str
    direction: str                    # LEFT | CENTER | RIGHT
    stereo_pan: float                 # -1.0 .. +1.0
    danger_score: float               # 0.0 .. 1.0
    ttc_s: Optional[float] = None
    is_moving: bool = False
    is_approaching: bool = False
    earcon: str = "obstacle_near"     # danger_stop | vehicle_warn | obstacle_near | step_down | info
    guidance_text: str = ""           # Concise telegraphic voice instruction
    bbox: Optional[tuple] = None
    confidence: float = 1.0
    traffic_light_state: Optional[str] = None


@dataclass
class FrameAssessment:
    """Complete safety assessment for one processed frame."""

    context: ContextState
    alert_priority: AlertPriority
    alert_zone: str                   # CRITICAL | WARNING | CAUTION | SAFE
    primary_threat: Optional[ThreatItem]
    threats: List[ThreatItem] = field(default_factory=list)
    recommended_corridor: str = "CENTER"
    sector_clearances_m: List[float] = field(default_factory=lambda: [4.0, 4.0, 4.0, 4.0, 4.0])
    traffic_light_state: Optional[str] = None
    ultrasonic_cm: Optional[float] = None
    surface_under_feet: str = "UNKNOWN"
    road_adjacent_side: Optional[str] = None
    footpath_side: Optional[str] = None


class ThreatEngine:
    """Evaluates all fused hazards under the active Home/Indoor/Sidewalk/Road safety profile."""

    def __init__(self, ultrasonic_critical_cm: float = 70.0, ultrasonic_warning_cm: float = 140.0):
        self.ultrasonic_critical_cm = ultrasonic_critical_cm
        self.ultrasonic_warning_cm = ultrasonic_warning_cm

    def evaluate(
        self,
        tracks: List[TrackedObject],
        context_state: ContextState,
        depth: Optional[DepthAnalysis],
        ultrasonic_cm: Optional[float] = None,
        ultrasonic_closing_mps: float = 0.0,
        segmentation: Optional[SegmentationAnalysis] = None,
    ) -> FrameAssessment:
        profile = context_state.profile
        threats: List[ThreatItem] = []

        # Build 5-sector clearance map (preferring depth map, refined by tracked boxes)
        sectors = list(depth.sector_min_dist_m) if depth is not None else [4.0, 4.0, 4.0, 4.0, 4.0]
        for trk in tracks:
            if trk.category == ObjectCategory.ROAD_SIGN and trk.class_name == "traffic light":
                continue
            s_idx = self._pan_to_sector(trk.stereo_pan)
            sectors[s_idx] = min(sectors[s_idx], trk.distance_m)
        if ultrasonic_cm is not None and 5.0 < ultrasonic_cm <= 360.0:
            sectors[2] = min(sectors[2], ultrasonic_cm / 100.0)

        rec_corridor = self._safe_steering_direction(sectors)
        active_tl_state: Optional[str] = None

        # 1. Raw Ultrasonic Safety Reflex (catches glass, blank walls, or anything < 70cm)
        if ultrasonic_cm is not None and 5.0 < ultrasonic_cm <= self.ultrasonic_warning_cm:
            sonar_m = ultrasonic_cm / 100.0
            fast_sonar_approach = ultrasonic_closing_mps >= 1.2 and sonar_m <= 1.4
            if ultrasonic_cm <= self.ultrasonic_critical_cm or fast_sonar_approach:
                # Check if a tracked object in CENTER already matches this distance so we name it!
                center_match = self._find_center_track(tracks, sonar_m)
                name = center_match.spoken_name if center_match else "obstacle"
                steer = self._steer_suffix(rec_corridor, urgent=True)
                threats.append(
                    ThreatItem(
                        threat_id="sonar_reflex",
                        class_name=center_match.class_name if center_match else "obstacle",
                        spoken_name=name,
                        category=center_match.category if center_match else ObjectCategory.STRUCTURAL,
                        priority=AlertPriority.CRITICAL,
                        zone="CRITICAL",
                        distance_m=round(sonar_m, 2),
                        distance_source="ultrasonic",
                        direction="CENTER",
                        stereo_pan=0.0,
                        danger_score=1.0,
                        ttc_s=round(sonar_m / ultrasonic_closing_mps, 2) if ultrasonic_closing_mps > 0.5 else None,
                        is_moving=fast_sonar_approach,
                        is_approaching=fast_sonar_approach,
                        earcon="danger_stop",
                        guidance_text=f"Stop! {name.capitalize()} right ahead{steer}",
                        bbox=center_match.bbox if center_match else None,
                        confidence=0.98,
                    )
                )

        # 2. Evaluate all confirmed tracked objects
        for trk in tracks:
            if trk.class_name == "traffic light":
                if trk.traffic_light_state in ("RED", "YELLOW", "GREEN"):
                    active_tl_state = trk.traffic_light_state
                    if profile.enable_traffic_lights and trk.traffic_light_state == "RED":
                        threats.append(
                            ThreatItem(
                                threat_id=f"tl_{trk.track_id}",
                                class_name="traffic light",
                                spoken_name="red light",
                                category=ObjectCategory.ROAD_SIGN,
                                priority=AlertPriority.INFO,
                                zone="INFO",
                                distance_m=trk.distance_m,
                                distance_source=trk.distance_source,
                                direction=trk.direction,
                                stereo_pan=trk.stereo_pan,
                                danger_score=0.35,
                                earcon="info",
                                guidance_text="Red traffic light ahead",
                                bbox=trk.bbox,
                                confidence=trk.confidence,
                                traffic_light_state="RED",
                            )
                        )
                continue

            item = self._evaluate_track(trk, profile, sectors, rec_corridor)
            if item is not None:
                threats.append(item)

        # 3. Floor Drop-off / Stairs / Curb Hazard (from Depth Analysis)
        if profile.enable_dropoff_check and depth is not None and depth.dropoff_hazard is not None:
            drop = depth.dropoff_hazard
            d_m = float(drop["distance_m"])
            is_crit = d_m < 1.15
            threats.append(
                ThreatItem(
                    threat_id="depth_dropoff",
                    class_name="step_down",
                    spoken_name="step down",
                    category=ObjectCategory.STRUCTURAL,
                    priority=AlertPriority.CRITICAL if is_crit else AlertPriority.WARNING,
                    zone="CRITICAL" if is_crit else "WARNING",
                    distance_m=d_m,
                    distance_source="depth_calibrated" if depth.is_sonar_calibrated else "depth_est",
                    direction="CENTER",
                    stereo_pan=0.0,
                    danger_score=0.95 if is_crit else 0.78,
                    earcon="step_down",
                    guidance_text="Stop! Step down ahead" if is_crit else "Caution, step down ahead",
                    confidence=0.85,
                )
            )

        # 3.5. SegFormer Pixel-Level Surface & Named Structural Hazards
        #      (footpath drift, stepped onto road, stairs, poles, walls, doors, fences, water, trees, bins)
        if segmentation is not None and segmentation.is_ready:
            self._evaluate_segmentation_threats(segmentation, profile, tracks, threats, rec_corridor)

        # 4. Unlabeled Obstacle / Wall / Low Overhang (from Depth + Ultrasonic)
        if depth is not None and depth.unlabeled_obstacle is not None:
            obs = depth.unlabeled_obstacle
            d_m = float(obs["distance_m"])
            already_covered = any(
                t.direction == "CENTER" and abs(t.distance_m - d_m) < 0.75 for t in threats
            )
            if not already_covered and d_m <= profile.warning_dist_m:
                is_crit = d_m <= profile.critical_dist_m
                name = obs["spoken_name"]
                steer = self._steer_suffix(rec_corridor, urgent=is_crit)
                threats.append(
                    ThreatItem(
                        threat_id=f"depth_{obs['class_name']}",
                        class_name=obs["class_name"],
                        spoken_name=name,
                        category=ObjectCategory.STRUCTURAL,
                        priority=AlertPriority.CRITICAL if is_crit else AlertPriority.WARNING,
                        zone="CRITICAL" if is_crit else "WARNING",
                        distance_m=round(d_m, 2),
                        distance_source=obs.get("source", "depth_est"),
                        direction="CENTER",
                        stereo_pan=0.0,
                        danger_score=0.92 if is_crit else 0.68,
                        earcon="danger_stop" if is_crit else "obstacle_near",
                        guidance_text=(
                            f"Stop! {name.capitalize()} ahead{steer}"
                            if is_crit
                            else f"{name.capitalize()} ahead{steer}"
                        ),
                        confidence=0.80,
                    )
                )

        # Sort by priority (CRITICAL first), then danger_score descending, then closest distance
        threats.sort(key=lambda t: (int(t.priority), -t.danger_score, t.distance_m))

        primary = threats[0] if threats else None
        alert_priority = primary.priority if primary else AlertPriority.NONE
        alert_zone = primary.zone if primary else "SAFE"

        return FrameAssessment(
            context=context_state,
            alert_priority=alert_priority,
            alert_zone=alert_zone,
            primary_threat=primary,
            threats=threats,
            recommended_corridor=rec_corridor,
            sector_clearances_m=[round(s, 2) for s in sectors],
            traffic_light_state=active_tl_state,
            ultrasonic_cm=ultrasonic_cm,
            surface_under_feet=segmentation.surface_under_feet if (segmentation and segmentation.is_ready) else "UNKNOWN",
            road_adjacent_side=segmentation.road_adjacent_side if (segmentation and segmentation.is_ready) else None,
            footpath_side=segmentation.footpath_side if (segmentation and segmentation.is_ready) else None,
        )

    def _evaluate_segmentation_threats(
        self,
        seg: SegmentationAnalysis,
        profile,
        tracks: List[TrackedObject],
        threats: List[ThreatItem],
        rec_corridor: str,
    ) -> None:
        """Convert SegFormer footpath/road awareness & named structural labels into actionable alerts."""
        # A. Stepped onto active road -> warn and guide back onto footpath if visible!
        if seg.surface_under_feet == "ROAD":
            if seg.footpath_side in ("LEFT", "RIGHT"):
                guidance = f"On road, move {seg.footpath_side.lower()} to footpath"
                pan = -0.6 if seg.footpath_side == "RIGHT" else 0.6
            else:
                guidance = "On road, watch for traffic"
                pan = 0.0
            threats.append(
                ThreatItem(
                    threat_id="seg_on_road",
                    class_name="on_road",
                    spoken_name="active road",
                    category=ObjectCategory.STRUCTURAL,
                    priority=AlertPriority.WARNING,
                    zone="WARNING",
                    distance_m=0.5,
                    distance_source="segformer",
                    direction="CENTER",
                    stereo_pan=pan,
                    danger_score=0.84,
                    earcon="vehicle_warn",
                    guidance_text=guidance,
                    confidence=0.90,
                )
            )
        # B. Walking on footpath, drifting toward adjacent road edge -> steer back onto footpath!
        elif seg.surface_under_feet == "FOOTPATH" and seg.footpath_drift_side in ("LEFT", "RIGHT"):
            road_side = seg.footpath_drift_side
            safe_side = "right" if road_side == "LEFT" else "left"
            pan = -0.75 if road_side == "LEFT" else 0.75
            threats.append(
                ThreatItem(
                    threat_id="seg_road_drift",
                    class_name="road_edge",
                    spoken_name="road edge",
                    category=ObjectCategory.STRUCTURAL,
                    priority=AlertPriority.WARNING,
                    zone="WARNING",
                    distance_m=0.8,
                    distance_source="segformer",
                    direction=road_side,
                    stereo_pan=pan,
                    danger_score=0.82,
                    earcon="vehicle_warn",
                    guidance_text=f"Road edge on {road_side.lower()}, keep {safe_side} on footpath",
                    confidence=0.88,
                )
            )

        # C. Named structural hazards (stairs, poles, doors, walls, fences, water, trees, bins, cabinets)
        is_indoor = profile.context in (EnvironmentContext.INDOOR_HOME, EnvironmentContext.INDOOR_PUBLIC)
        for haz in seg.structural_hazards:
            # Skip if a YOLO object already overlaps heavily with this mask box
            if any(self._box_iou(haz.bbox, trk.bbox) > 0.35 for trk in tracks):
                continue

            item = self._evaluate_structural_hazard(haz, profile, rec_corridor, is_indoor)
            if item is not None:
                threats.append(item)

    def _evaluate_structural_hazard(
        self,
        haz: StructuralHazard,
        profile,
        rec_corridor: str,
        is_indoor: bool,
    ) -> Optional[ThreatItem]:
        d_m = haz.distance_m
        in_center = haz.direction == "CENTER"
        spec = CLASS_SPECS.get(haz.class_name)
        base_risk = spec.base_risk if spec else 0.75

        # 1. Stairs & Water hazards -> alert early even from 2.8-3.2m
        if haz.class_name in ("stairs", "water"):
            max_d = 3.2 if haz.class_name == "stairs" else 2.6
            if d_m > max_d:
                return None
            crit_d = 1.25 if haz.class_name == "stairs" else 1.0
            is_crit = d_m <= crit_d and in_center
            prio = AlertPriority.CRITICAL if is_crit else AlertPriority.WARNING
            zone = "CRITICAL" if is_crit else "WARNING"
            if haz.class_name == "stairs":
                guidance = "Stop! Stairs right ahead" if is_crit else f"Stairs {self._dir_word(haz.direction)}, slow down"
            else:
                steer = self._steer_suffix(rec_corridor, urgent=is_crit)
                guidance = f"Stop! Water hazard ahead{steer}" if is_crit else f"Water hazard {self._dir_word(haz.direction)}{steer}"
            return ThreatItem(
                threat_id=f"seg_{haz.class_name}_{haz.direction}",
                class_name=haz.class_name,
                spoken_name=haz.spoken_name,
                category=ObjectCategory.STRUCTURAL,
                priority=prio,
                zone=zone,
                distance_m=d_m,
                distance_source=haz.distance_source,
                direction=haz.direction,
                stereo_pan=haz.stereo_pan,
                danger_score=round(min(1.0, (0.94 if is_crit else 0.78) * base_risk), 3),
                earcon="step_down",
                guidance_text=guidance,
                bbox=haz.bbox,
                confidence=haz.confidence,
            )

        # 2. Walls, doors, cabinets, counters -> primarily alert when close in walking path (especially at home!)
        if haz.class_name in ("wall", "door", "cabinet", "counter"):
            max_d = profile.warning_dist_m if is_indoor else 1.65
            if not in_center and d_m > profile.critical_dist_m:
                return None
            if d_m > max_d:
                return None
            is_crit = d_m <= profile.critical_dist_m and in_center
            prio = AlertPriority.CRITICAL if is_crit else AlertPriority.WARNING
            zone = "CRITICAL" if is_crit else "WARNING"
            name = haz.spoken_name.capitalize()
            steer = self._steer_suffix(rec_corridor, urgent=is_crit)
            if haz.class_name == "door":
                guidance = f"Stop! Door right ahead" if is_crit else f"Door {self._dir_word(haz.direction)}, slow down"
            else:
                guidance = f"Stop! {name} ahead{steer}" if is_crit else f"{name} {self._dir_word(haz.direction)}{steer}"
            return ThreatItem(
                threat_id=f"seg_{haz.class_name}_{haz.direction}",
                class_name=haz.class_name,
                spoken_name=haz.spoken_name,
                category=ObjectCategory.STRUCTURAL,
                priority=prio,
                zone=zone,
                distance_m=d_m,
                distance_source=haz.distance_source,
                direction=haz.direction,
                stereo_pan=haz.stereo_pan,
                danger_score=round(min(1.0, (0.91 if is_crit else 0.70) * base_risk), 3),
                earcon="danger_stop" if is_crit else "obstacle_near",
                guidance_text=guidance,
                bbox=haz.bbox,
                confidence=haz.confidence,
            )

        # 3. Poles, fences, trees, trash bins, boxes, signboards
        max_d = profile.warning_dist_m + 0.4 if in_center else profile.critical_dist_m + 0.35
        if d_m > max_d:
            return None
        is_crit = (d_m <= profile.critical_dist_m and in_center) or d_m <= 0.65
        prio = AlertPriority.CRITICAL if is_crit else AlertPriority.WARNING
        zone = "CRITICAL" if is_crit else "WARNING"
        name = haz.spoken_name.capitalize()
        if in_center:
            steer = self._steer_suffix(rec_corridor, urgent=is_crit)
            guidance = f"Stop! {name} ahead{steer}" if is_crit else f"{name} ahead{steer}"
        else:
            opposite = "right" if haz.direction == "LEFT" else "left"
            guidance = f"{name} {self._dir_word(haz.direction)}, keep {opposite}"

        return ThreatItem(
            threat_id=f"seg_{haz.class_name}_{haz.direction}",
            class_name=haz.class_name,
            spoken_name=haz.spoken_name,
            category=ObjectCategory.STRUCTURAL,
            priority=prio,
            zone=zone,
            distance_m=d_m,
            distance_source=haz.distance_source,
            direction=haz.direction,
            stereo_pan=haz.stereo_pan,
            danger_score=round(min(1.0, (0.90 if is_crit else 0.72) * base_risk), 3),
            earcon="danger_stop" if is_crit else "obstacle_near",
            guidance_text=guidance,
            bbox=haz.bbox,
            confidence=haz.confidence,
        )

    @staticmethod
    def _box_iou(a: tuple, b: tuple) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        ix1, iy1 = max(ax, bx), max(ay, by)
        ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0.0:
            return 0.0
        return inter / max(aw * ah + bw * bh - inter, 1e-6)

    def _evaluate_track(
        self,
        trk: TrackedObject,
        profile,
        sectors: List[float],
        rec_corridor: str,
    ) -> Optional[ThreatItem]:
        is_vehicle = trk.category in (ObjectCategory.VEHICLE_FAST, ObjectCategory.VEHICLE_LIGHT)
        max_dist = profile.max_vehicle_dist_m if is_vehicle else profile.max_static_dist_m
        min_conf = profile.min_conf_vehicle if is_vehicle else profile.min_conf_static

        if trk.confidence < min_conf and trk.area_ratio < 0.14:
            return None
        if trk.distance_m > max_dist and not (is_vehicle and trk.is_approaching):
            return None

        spec = CLASS_SPECS.get(trk.class_name)
        base_risk = spec.base_risk if spec else 0.55

        # ── Vehicle-Specific Kinematics & Accident Prevention Logic ──
        if is_vehicle:
            return self._evaluate_vehicle(trk, profile, rec_corridor, base_risk)

        # ── Non-Vehicle Obstacles (Furniture, Pedestrians, Poles, Animals, Bags) ──
        in_path = trk.direction == "CENTER" or trk.predicted_corridor_hit

        # Suppress side-wall room clutter in HOME mode when walking straight past it
        if (
            profile.context == EnvironmentContext.INDOOR_HOME
            and not in_path
            and not trk.is_approaching
            and trk.distance_m > 1.25
        ):
            return None

        # Determine zone & priority
        if (
            (trk.distance_m <= profile.critical_dist_m and in_path)
            or (trk.ttc_s is not None and trk.ttc_s <= profile.ttc_critical_s and trk.predicted_corridor_hit)
            or (trk.distance_m <= 0.55)
        ):
            priority = AlertPriority.CRITICAL
            zone = "CRITICAL"
            earcon = "danger_stop"
        elif (
            (trk.distance_m <= profile.warning_dist_m and in_path)
            or (trk.distance_m <= profile.critical_dist_m * 1.15)
            or (trk.ttc_s is not None and trk.ttc_s <= profile.ttc_warning_s and trk.predicted_corridor_hit)
        ):
            priority = AlertPriority.WARNING
            zone = "WARNING"
            earcon = "obstacle_near"
        elif trk.distance_m <= profile.caution_dist_m and in_path:
            priority = AlertPriority.INFO
            zone = "CAUTION"
            earcon = "info"
        else:
            return None

        # Composite danger score
        dist_factor = max(0.0, 1.0 - trk.distance_m / max(max_dist, 0.5))
        corridor_factor = 1.0 if in_path else 0.45
        ttc_boost = max(0.0, 1.0 - (trk.ttc_s / 4.0)) * 0.35 if trk.ttc_s is not None else 0.0
        danger = min(1.0, dist_factor * 0.55 + corridor_factor * 0.25 + base_risk * 0.20 + ttc_boost)

        guidance = self._build_obstacle_guidance(trk, priority, rec_corridor)
        return ThreatItem(
            threat_id=f"trk_{trk.track_id}",
            class_name=trk.class_name,
            spoken_name=trk.spoken_name,
            category=trk.category,
            priority=priority,
            zone=zone,
            distance_m=round(trk.distance_m, 2),
            distance_source=trk.distance_source,
            direction=trk.direction,
            stereo_pan=trk.stereo_pan,
            danger_score=round(danger, 3),
            ttc_s=trk.ttc_s,
            is_moving=trk.is_moving,
            is_approaching=trk.is_approaching,
            earcon=earcon,
            guidance_text=guidance,
            bbox=trk.bbox,
            confidence=trk.confidence,
        )

    def _evaluate_vehicle(
        self,
        trk: TrackedObject,
        profile,
        rec_corridor: str,
        base_risk: float,
    ) -> Optional[ThreatItem]:
        """
        Smart traffic risk model:
          - Approaching or corridor-intersecting vehicle with low TTC -> IMMEDIATE CRITICAL!
          - Moving vehicle nearby on the road -> WARNING with direction.
          - Parked car on the far side -> downgraded so the wearer isn't spammed with false panic.
        """
        approaching = trk.is_approaching or (trk.ttc_s is not None and trk.ttc_s <= profile.ttc_warning_s)
        in_collision_cone = trk.predicted_corridor_hit or trk.direction == "CENTER"
        very_close_static = trk.distance_m <= 2.0 and in_collision_cone

        # Parked car off to the side at safe distance -> ignore or low INFO
        if not trk.is_moving and not approaching and not in_collision_cone and trk.distance_m > 2.5:
            return None

        if (
            (approaching and trk.ttc_s is not None and trk.ttc_s <= profile.ttc_critical_s and in_collision_cone)
            or (approaching and trk.distance_m <= 6.5 and in_collision_cone)
            or very_close_static
        ):
            priority = AlertPriority.CRITICAL
            zone = "CRITICAL"
            earcon = "danger_stop"
            dir_phrase = self._dir_word(trk.direction)
            if approaching:
                guidance = f"Stop! {trk.spoken_name.capitalize()} approaching {dir_phrase}"
            else:
                steer = self._steer_suffix(rec_corridor, urgent=True)
                guidance = f"Stop! {trk.spoken_name.capitalize()} {dir_phrase}{steer}"
        elif (
            (approaching and trk.ttc_s is not None and trk.ttc_s <= profile.ttc_warning_s)
            or (trk.is_moving and trk.distance_m <= 14.0 and profile.context == EnvironmentContext.ROAD_TRAFFIC)
            or (trk.is_moving and trk.distance_m <= 9.0)
            or (trk.distance_m <= 3.5 and in_collision_cone)
        ):
            priority = AlertPriority.WARNING
            zone = "WARNING"
            earcon = "vehicle_warn"
            dir_phrase = self._dir_word(trk.direction)
            if trk.is_moving or approaching:
                guidance = f"Caution, {trk.spoken_name} moving {dir_phrase}"
            else:
                steer = self._steer_suffix(rec_corridor, urgent=False)
                guidance = f"Parked {trk.spoken_name} {dir_phrase}{steer}"
        elif trk.is_moving and profile.context == EnvironmentContext.ROAD_TRAFFIC:
            priority = AlertPriority.INFO
            zone = "CAUTION"
            earcon = "vehicle_warn"
            guidance = f"{trk.spoken_name.capitalize()} {self._dir_word(trk.direction)}"
        else:
            return None

        ttc_score = max(0.0, 1.0 - (trk.ttc_s / 6.0)) if trk.ttc_s is not None else 0.0
        dist_score = max(0.0, 1.0 - (trk.distance_m / max(profile.max_vehicle_dist_m, 1.0)))
        motion_bonus = 0.35 if approaching else (0.20 if trk.is_moving else 0.0)
        danger = min(1.0, (dist_score * 0.35 + ttc_score * 0.45 + motion_bonus) * min(profile.vehicle_risk_multiplier / 2.0, 1.25) * base_risk)
        if priority == AlertPriority.CRITICAL:
            danger = max(danger, 0.92)

        return ThreatItem(
            threat_id=f"trk_{trk.track_id}",
            class_name=trk.class_name,
            spoken_name=trk.spoken_name,
            category=trk.category,
            priority=priority,
            zone=zone,
            distance_m=round(trk.distance_m, 2),
            distance_source=trk.distance_source,
            direction=trk.direction,
            stereo_pan=trk.stereo_pan,
            danger_score=round(danger, 3),
            ttc_s=trk.ttc_s,
            is_moving=trk.is_moving,
            is_approaching=approaching,
            earcon=earcon,
            guidance_text=guidance,
            bbox=trk.bbox,
            confidence=trk.confidence,
        )

    def _build_obstacle_guidance(
        self, trk: TrackedObject, priority: AlertPriority, rec_corridor: str
    ) -> str:
        name = trk.spoken_name.capitalize()
        dir_phrase = self._dir_word(trk.direction)

        if priority == AlertPriority.CRITICAL:
            if rec_corridor == "STOP":
                return f"Stop! {name} {dir_phrase}"
            if trk.direction == "CENTER":
                return f"Stop! {name} ahead, move {rec_corridor.lower()}"
            opposite = "right" if trk.direction == "LEFT" else "left"
            if rec_corridor.lower() == opposite:
                return f"{name} close {dir_phrase}, step {opposite}"
            return f"Stop! {name} close {dir_phrase}"

        if trk.is_approaching:
            return f"Caution, {trk.spoken_name} approaching {dir_phrase}"

        if trk.direction == "CENTER":
            if rec_corridor in ("LEFT", "RIGHT"):
                return f"{name} ahead, move {rec_corridor.lower()}"
            return f"{name} ahead, slow down"
        if trk.direction == "LEFT":
            return f"{name} left, keep right" if rec_corridor != "STOP" else f"{name} left, slow down"
        return f"{name} right, keep left" if rec_corridor != "STOP" else f"{name} right, slow down"

    @staticmethod
    def _find_center_track(tracks: List[TrackedObject], sonar_m: float) -> Optional[TrackedObject]:
        best = None
        best_err = 99.0
        for trk in tracks:
            if trk.direction == "CENTER":
                err = abs(trk.distance_m - sonar_m)
                if err < 1.2 and err < best_err:
                    best = trk
                    best_err = err
        return best

    @staticmethod
    def _pan_to_sector(pan: float) -> int:
        # Map [-1, +1] to sector index 0..4
        idx = int(((pan + 1.0) * 0.5) * 5.0)
        return max(0, min(4, idx))

    @staticmethod
    def _safe_steering_direction(sectors: List[float]) -> str:
        if len(sectors) != 5:
            return "CENTER"
        left_clear = min(sectors[0], sectors[1])
        center_clear = sectors[2]
        right_clear = min(sectors[3], sectors[4])
        if center_clear >= 1.6:
            return "CENTER"
        if left_clear < 0.95 and right_clear < 0.95:
            return "STOP"
        if left_clear >= right_clear:
            return "LEFT"
        return "RIGHT"

    @staticmethod
    def _steer_suffix(rec_corridor: str, urgent: bool) -> str:
        if rec_corridor == "LEFT":
            return ", move left"
        if rec_corridor == "RIGHT":
            return ", move right"
        return "" if urgent else ", slow down"

    @staticmethod
    def _dir_word(direction: str) -> str:
        return {"LEFT": "on left", "RIGHT": "on right", "CENTER": "ahead"}.get(direction, "ahead")
