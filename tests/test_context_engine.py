"""Safety verification tests for ContextEngine (Home vs. Road & Fail-Safe Hysteresis)."""

from server.config import CLASS_SPECS, EnvironmentContext
from server.engine.context_engine import ContextEngine
from server.vision.depth_estimator import DepthAnalysis
from server.vision.detector import Detection


def _det(cls: str, conf: float = 0.85, bbox=(100, 100, 120, 120)) -> Detection:
    spec = CLASS_SPECS[cls]
    x, y, w, h = bbox
    return Detection(
        bbox=bbox,
        class_name=cls,
        spoken_name=spec.spoken_name,
        class_id=0,
        category=spec.category,
        confidence=conf,
        center_x=x + w / 2,
        center_y=y + h / 2,
        area_ratio=(w * h) / (640 * 480),
        is_truncated=False,
    )


def test_home_context_detected_with_indoor_furniture():
    engine = ContextEngine(initial_context=EnvironmentContext.INDOOR_HOME)
    depth = DepthAnalysis(median_scene_depth_m=2.5, far_fraction=0.02)
    st = engine.update(
        detections=[_det("couch"), _det("dining table"), _det("tv")],
        depth=depth,
        now=100.0,
    )
    assert st.context == EnvironmentContext.INDOOR_HOME
    assert st.evidence["INDOOR_HOME"] > st.evidence["ROAD_TRAFFIC"]


def test_instant_escalation_to_road_on_moving_car():
    engine = ContextEngine(initial_context=EnvironmentContext.INDOOR_HOME)
    st = engine.update(
        detections=[_det("car", conf=0.82)],
        has_moving_vehicle=True,
        now=200.0,
    )
    assert st.context == EnvironmentContext.ROAD_TRAFFIC
    assert st.just_changed is True


def test_road_hysteresis_does_not_drop_on_brief_occlusion():
    engine = ContextEngine(
        initial_context=EnvironmentContext.INDOOR_HOME,
        deescalate_hold_seconds=4.0,
    )
    # Escalate to ROAD
    st1 = engine.update(detections=[_det("car")], has_moving_vehicle=True, now=300.0)
    assert st1.context == EnvironmentContext.ROAD_TRAFFIC

    # Brief 1.5s indoor-like frame (e.g., walking under overpass) must NOT drop ROAD mode
    indoor_depth = DepthAnalysis(median_scene_depth_m=2.4, far_fraction=0.02)
    st2 = engine.update(
        detections=[_det("chair"), _det("couch")],
        depth=indoor_depth,
        has_moving_vehicle=False,
        now=301.5,
    )
    assert st2.context == EnvironmentContext.ROAD_TRAFFIC

    # After >4s of sustained indoor evidence, safely relax back to INDOOR_HOME
    for t in (304.5, 306.0, 308.0, 310.0):
        st = engine.update(
            detections=[_det("couch"), _det("bed"), _det("tv")],
            depth=indoor_depth,
            has_moving_vehicle=False,
            now=t,
        )
    assert st.context == EnvironmentContext.INDOOR_HOME


def test_manual_override_locks_and_releases():
    engine = ContextEngine()
    engine.set_manual_override(EnvironmentContext.ROAD_TRAFFIC)
    st = engine.update(detections=[_det("bed")], now=400.0)
    assert st.context == EnvironmentContext.ROAD_TRAFFIC
    assert st.manual_override == EnvironmentContext.ROAD_TRAFFIC

    engine.set_manual_override(None)
    assert engine.current_context == EnvironmentContext.ROAD_TRAFFIC
