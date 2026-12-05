"""Safety verification tests for SegFormer ADE20K footpath/road awareness & structural hazard alerts."""

import numpy as np

from server.config import AlertPriority, EnvironmentContext
from server.engine.context_engine import ContextEngine
from server.engine.threat_engine import ThreatEngine
from server.vision.depth_estimator import DepthAnalysis
from server.vision.segmenter import SemanticSegmenter


def test_footpath_next_to_road_escalates_and_warns_on_drift():
    # 128x128 synthetic ADE20K mask: sky (2) top, sidewalk (11) left+center bottom,
    # road (6) encroaching into the right edge of the lower walking zone
    mask = np.full((128, 128), 1, dtype=np.uint8)   # building background
    mask[:35, :] = 2                                # sky
    mask[80:, :78] = 11                             # sidewalk / footpath
    mask[80:, 78:] = 6                              # road encroaching on right!

    seg = SemanticSegmenter.analyze_mask(mask, frame_w=640, frame_h=480)
    assert seg.surface_under_feet == "FOOTPATH"
    assert seg.road_adjacent_side == "RIGHT"
    assert seg.footpath_drift_side == "RIGHT"

    ctx_engine = ContextEngine(initial_context=EnvironmentContext.INDOOR_HOME)
    ctx_state = ctx_engine.update(detections=[], segmentation=seg, now=100.0)
    assert ctx_state.context in (EnvironmentContext.OUTDOOR_WALKWAY, EnvironmentContext.ROAD_TRAFFIC)

    threat_engine = ThreatEngine()
    assessment = threat_engine.evaluate(tracks=[], context_state=ctx_state, depth=None, segmentation=seg)
    assert assessment.primary_threat is not None
    assert "road edge" in assessment.primary_threat.guidance_text.lower()
    assert "keep left" in assessment.primary_threat.guidance_text.lower()
    assert assessment.primary_threat.stereo_pan > 0.5  # panned right toward road edge


def test_stepped_onto_road_guides_back_to_footpath():
    mask = np.full((128, 128), 2, dtype=np.uint8)   # sky
    mask[80:, :40] = 11                             # footpath safely on LEFT
    mask[80:, 40:] = 6                              # active road under wearer's feet!

    seg = SemanticSegmenter.analyze_mask(mask, frame_w=640, frame_h=480)
    assert seg.surface_under_feet == "ROAD"
    assert seg.footpath_side == "LEFT"

    ctx_engine = ContextEngine(initial_context=EnvironmentContext.INDOOR_HOME)
    ctx_state = ctx_engine.update(detections=[], segmentation=seg, now=200.0)
    assert ctx_state.context == EnvironmentContext.ROAD_TRAFFIC

    threat_engine = ThreatEngine()
    assessment = threat_engine.evaluate(tracks=[], context_state=ctx_state, depth=None, segmentation=seg)
    assert assessment.primary_threat is not None
    assert "move left to footpath" in assessment.primary_threat.guidance_text.lower()


def test_named_pole_and_stairs_hazards_trigger_specific_alerts():
    # Outdoor sidewalk with a thin vertical pole (93) dead-center and stairs (53) ahead
    mask = np.full((128, 128), 11, dtype=np.uint8)  # sidewalk
    mask[:30, :] = 2                                # sky
    mask[25:105, 58:70] = 93                        # thin street pole dead center (~0.6% -> widen slightly to 12px = 0.7%..1.2%)
    mask[25:105, 56:72] = 93                        # pole: 80*16 / 16384 = 7.8%
    mask[85:115, 20:55] = 53                        # stairs on left

    depth_map = np.full((128, 128), 4.0, dtype=np.float32)
    depth_map[25:105, 56:72] = 1.25                 # pole at 1.25m
    depth_map[85:115, 20:55] = 1.80                 # stairs at 1.80m
    depth = DepthAnalysis(depth_map_m=depth_map, is_neural=True, is_sonar_calibrated=True)

    seg = SemanticSegmenter.analyze_mask(mask, frame_w=640, frame_h=480, depth=depth)
    names = {h.class_name for h in seg.structural_hazards}
    assert "pole" in names
    assert "stairs" in names

    ctx_engine = ContextEngine(initial_context=EnvironmentContext.OUTDOOR_WALKWAY)
    ctx_state = ctx_engine.update(detections=[], segmentation=seg, depth=depth, now=300.0)
    threat_engine = ThreatEngine()
    assessment = threat_engine.evaluate(tracks=[], context_state=ctx_state, depth=depth, segmentation=seg)

    alert_classes = {t.class_name for t in assessment.threats}
    assert "pole" in alert_classes
    assert "stairs" in alert_classes
    stairs_threat = next(t for t in assessment.threats if t.class_name == "stairs")
    assert stairs_threat.earcon == "step_down"
    assert "stairs" in stairs_threat.guidance_text.lower()


def test_home_indoor_wall_and_door_alert_with_sonar_depth():
    # Indoor home room: ceiling (5) top, floor (3) bottom, close door (14) dead center
    mask = np.full((128, 128), 0, dtype=np.uint8)   # wall
    mask[:24, :] = 5                                # ceiling
    mask[96:, :] = 3                                # indoor floor
    mask[26:98, 44:84] = 14                         # door dead center

    depth_map = np.full((128, 128), 1.35, dtype=np.float32)
    depth = DepthAnalysis(depth_map_m=depth_map, is_neural=True, is_sonar_calibrated=True, median_scene_depth_m=1.4, far_fraction=0.0)

    seg = SemanticSegmenter.analyze_mask(mask, frame_w=640, frame_h=480, depth=depth)
    assert seg.surface_under_feet == "INDOOR_FLOOR"

    ctx_engine = ContextEngine(initial_context=EnvironmentContext.INDOOR_HOME)
    ctx_state = ctx_engine.update(detections=[], segmentation=seg, depth=depth, now=400.0)
    assert ctx_state.context == EnvironmentContext.INDOOR_HOME

    threat_engine = ThreatEngine()
    assessment = threat_engine.evaluate(tracks=[], context_state=ctx_state, depth=depth, segmentation=seg)
    alert_classes = {t.class_name for t in assessment.threats}
    assert "door" in alert_classes
    door_threat = next(t for t in assessment.threats if t.class_name == "door")
    assert door_threat.priority == AlertPriority.WARNING
    assert "door" in door_threat.guidance_text.lower()
