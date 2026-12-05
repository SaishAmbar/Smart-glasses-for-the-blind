"""
Context Engine — Bayesian Environment State Machine with Fail-Safe Hysteresis.

Determines whether the user is in:
  - INDOOR_HOME
  - INDOOR_PUBLIC
  - OUTDOOR_WALKWAY
  - ROAD_TRAFFIC

Design principle (Accident Prevention):
  - FAST ESCALATION (< 0.25s): Immediately enters ROAD_TRAFFIC when moving vehicles,
    multiple road cues, or traffic lights appear.
  - SLOW DE-ESCALATION (4.0s): Never drops out of ROAD_TRAFFIC due to a momentary
    occlusion, passing under a bridge, or turning away from traffic.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Deque, Dict, List, Optional, Tuple

from server.config import (
    CLASS_SPECS,
    CONTEXT_PROFILES,
    ContextProfile,
    EnvironmentContext,
    ObjectCategory,
)
from server.vision.depth_estimator import DepthAnalysis
from server.vision.detector import Detection
from server.vision.scene_classifier import ScenePrediction
from server.vision.segmenter import SegmentationAnalysis


CONTEXT_RISK_RANK: Dict[EnvironmentContext, int] = {
    EnvironmentContext.INDOOR_HOME: 0,
    EnvironmentContext.INDOOR_PUBLIC: 1,
    EnvironmentContext.OUTDOOR_WALKWAY: 2,
    EnvironmentContext.ROAD_TRAFFIC: 3,
}


@dataclass
class ContextState:
    """Current environment classification and diagnostic evidence."""

    context: EnvironmentContext
    profile: ContextProfile
    confidence: float
    manual_override: Optional[EnvironmentContext] = None
    evidence: Dict[str, float] = field(default_factory=dict)
    just_changed: bool = False
    previous_context: Optional[EnvironmentContext] = None
    surface_under_feet: str = "UNKNOWN"
    road_adjacent_side: Optional[str] = None


class ContextEngine:
    """Fuses visual scene cues, semantic object priors, and depth geometry over a sliding window."""

    def __init__(
        self,
        initial_context: EnvironmentContext = EnvironmentContext.INDOOR_HOME,
        window_seconds: float = 5.0,
        deescalate_hold_seconds: float = 4.0,
    ):
        self._current = initial_context
        self._manual_override: Optional[EnvironmentContext] = None
        self._window_seconds = window_seconds
        self._deescalate_hold_seconds = deescalate_hold_seconds

        # Sliding history of (timestamp, evidence_dict)
        self._history: Deque[Tuple[float, Dict[EnvironmentContext, float]]] = deque()
        self._last_road_trigger_ts: float = 0.0
        self._candidate_lower_context: Optional[EnvironmentContext] = None
        self._candidate_lower_since: float = 0.0

    @property
    def current_context(self) -> EnvironmentContext:
        return self._manual_override or self._current

    def set_manual_override(self, context: Optional[EnvironmentContext]) -> None:
        """Force a specific environment mode, or pass None to return to AUTO."""
        self._manual_override = context

    def update(
        self,
        detections: List[Detection],
        scene: Optional[ScenePrediction] = None,
        depth: Optional[DepthAnalysis] = None,
        segmentation: Optional[SegmentationAnalysis] = None,
        has_moving_vehicle: bool = False,
        now: Optional[float] = None,
    ) -> ContextState:
        """Update environment belief from current frame observations."""
        ts = now if now is not None else time.time()
        surface = segmentation.surface_under_feet if (segmentation and segmentation.is_ready) else "UNKNOWN"
        road_adj = segmentation.road_adjacent_side if (segmentation and segmentation.is_ready) else None

        if self._manual_override is not None:
            prev = self._current
            self._current = self._manual_override
            return ContextState(
                context=self._manual_override,
                profile=CONTEXT_PROFILES[self._manual_override],
                confidence=1.0,
                manual_override=self._manual_override,
                evidence={c.value: (1.0 if c == self._manual_override else 0.0) for c in EnvironmentContext},
                just_changed=(prev != self._manual_override),
                previous_context=prev if prev != self._manual_override else None,
                surface_under_feet=surface,
                road_adjacent_side=road_adj,
            )

        # Build instantaneous frame evidence across all 4 environments
        frame_scores: Dict[EnvironmentContext, float] = {c: 0.15 for c in EnvironmentContext}

        # 1. Visual scene probabilities (from async SceneClassifier)
        if scene is not None and scene.probs:
            for ctx, prob in scene.probs.items():
                frame_scores[ctx] += prob * 2.2

        # 2. Semantic object priors (strongest real-world signal!)
        vehicle_count = 0
        indoor_furniture_count = 0
        person_count = 0
        for det in detections:
            if det.confidence < 0.30:
                continue
            spec = CLASS_SPECS.get(det.class_name)
            if spec is None:
                continue
            if spec.category == ObjectCategory.VEHICLE_FAST:
                vehicle_count += 1
            if spec.category == ObjectCategory.FURNITURE and spec.context_hint == EnvironmentContext.INDOOR_HOME:
                indoor_furniture_count += 1
            if det.class_name == "person":
                person_count += 1
            if spec.context_hint is not None and spec.context_weight > 0:
                frame_scores[spec.context_hint] += spec.context_weight * det.confidence

        if person_count >= 3 and vehicle_count == 0 and indoor_furniture_count == 0:
            frame_scores[EnvironmentContext.INDOOR_PUBLIC] += 1.2

        # 3. Depth geometry cues (enclosed room vs open street)
        if depth is not None:
            if depth.median_scene_depth_m > 7.5 or depth.far_fraction > 0.35:
                frame_scores[EnvironmentContext.OUTDOOR_WALKWAY] += 1.0
                frame_scores[EnvironmentContext.ROAD_TRAFFIC] += 0.9
            elif depth.median_scene_depth_m < 3.4 and depth.far_fraction < 0.10:
                frame_scores[EnvironmentContext.INDOOR_HOME] += 1.0
                frame_scores[EnvironmentContext.INDOOR_PUBLIC] += 0.6

        # 4. Pixel-level SegFormer surface cues (footpath vs. road vs. indoor floor/ceiling!)
        seg_road_trigger = False
        seg_footpath_trigger = False
        if segmentation is not None and segmentation.is_ready:
            if segmentation.surface_under_feet == "ROAD" or segmentation.road_ratio >= 0.18:
                frame_scores[EnvironmentContext.ROAD_TRAFFIC] += 3.6
                frame_scores[EnvironmentContext.OUTDOOR_WALKWAY] += 1.2
                seg_road_trigger = True
            elif segmentation.surface_under_feet == "FOOTPATH" or segmentation.footpath_ratio >= 0.12:
                # Walking on a footpath -> busy outdoor pedestrian zone, keep alert for vehicles!
                frame_scores[EnvironmentContext.OUTDOOR_WALKWAY] += 3.2
                if segmentation.road_adjacent_side is not None or segmentation.road_ratio >= 0.06:
                    frame_scores[EnvironmentContext.ROAD_TRAFFIC] += 1.6
                    frame_scores[EnvironmentContext.OUTDOOR_WALKWAY] += 1.0
                seg_footpath_trigger = True
            elif segmentation.surface_under_feet == "INDOOR_FLOOR" or (
                segmentation.ceiling_ratio >= 0.06 and segmentation.sky_ratio < 0.04 and segmentation.road_ratio < 0.04
            ):
                frame_scores[EnvironmentContext.INDOOR_HOME] += 2.2
                frame_scores[EnvironmentContext.INDOOR_PUBLIC] += 1.4

            if segmentation.sky_ratio >= 0.12 and segmentation.building_ratio >= 0.08:
                frame_scores[EnvironmentContext.OUTDOOR_WALKWAY] += 1.4
                frame_scores[EnvironmentContext.ROAD_TRAFFIC] += 0.8
            if segmentation.road_ratio >= 0.10 and not seg_road_trigger:
                frame_scores[EnvironmentContext.ROAD_TRAFFIC] += 1.8

        # Push into sliding time window and prune expired entries
        self._history.append((ts, frame_scores))
        cutoff = ts - self._window_seconds
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()

        # Recency-weighted aggregation over window
        agg: Dict[EnvironmentContext, float] = {c: 0.0 for c in EnvironmentContext}
        for sample_ts, scores in self._history:
            age = max(0.0, ts - sample_ts)
            decay = max(0.25, 1.0 - (age / max(self._window_seconds, 0.1)) * 0.75)
            for ctx, val in scores.items():
                agg[ctx] += val * decay

        total = max(sum(agg.values()), 1e-6)
        posteriors = {ctx: val / total for ctx, val in agg.items()}

        # Instantaneous fail-safe escalation trigger for road/traffic or busy footpath
        prev_context = self._current
        target_context = max(posteriors, key=posteriors.get)
        road_trigger = (
            has_moving_vehicle
            or seg_road_trigger
            or vehicle_count >= 2
            or (vehicle_count >= 1 and posteriors[EnvironmentContext.ROAD_TRAFFIC] >= 0.32)
            or posteriors[EnvironmentContext.ROAD_TRAFFIC] >= 0.50
        )
        if road_trigger:
            self._last_road_trigger_ts = ts
            target_context = EnvironmentContext.ROAD_TRAFFIC
        elif seg_footpath_trigger and CONTEXT_RISK_RANK[target_context] < CONTEXT_RISK_RANK[EnvironmentContext.OUTDOOR_WALKWAY]:
            target_context = EnvironmentContext.OUTDOOR_WALKWAY

        # Asymmetric hysteresis: escalate immediately, relax slowly
        if CONTEXT_RISK_RANK[target_context] > CONTEXT_RISK_RANK[self._current]:
            self._current = target_context
            self._candidate_lower_context = None
            self._candidate_lower_since = 0.0
        elif CONTEXT_RISK_RANK[target_context] < CONTEXT_RISK_RANK[self._current]:
            # Never de-escalate from ROAD_TRAFFIC within hold window of last vehicle trigger
            if (
                self._current == EnvironmentContext.ROAD_TRAFFIC
                and (ts - self._last_road_trigger_ts) < self._deescalate_hold_seconds
            ):
                self._candidate_lower_context = None
                self._candidate_lower_since = 0.0
            else:
                if self._candidate_lower_context != target_context:
                    self._candidate_lower_context = target_context
                    self._candidate_lower_since = ts
                elif (ts - self._candidate_lower_since) >= self._deescalate_hold_seconds:
                    self._current = target_context
                    self._candidate_lower_context = None
                    self._candidate_lower_since = 0.0
        else:
            self._candidate_lower_context = None
            self._candidate_lower_since = 0.0

        changed = self._current != prev_context
        return ContextState(
            context=self._current,
            profile=CONTEXT_PROFILES[self._current],
            confidence=round(posteriors[self._current], 3),
            manual_override=None,
            evidence={c.value: round(p, 3) for c, p in posteriors.items()},
            just_changed=changed,
            previous_context=prev_context if changed else None,
            surface_under_feet=surface,
            road_adjacent_side=road_adj,
        )
