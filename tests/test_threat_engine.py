"""Safety verification tests for Tracker TTC, Ego-Motion Rejection, ThreatEngine, and AlertScheduler."""

from server.config import (
    AlertPriority,
    CAMERA_PROFILES,
    CLASS_SPECS,
    CONTEXT_PROFILES,
    EnvironmentContext,
)
from server.engine.alert_scheduler import AlertScheduler
from server.engine.context_engine import ContextState
from server.engine.threat_engine import ThreatEngine
from server.engine.tracker import EgoMotion, MultiObjectTracker
from server.vision.detector import Detection


def _det(cls: str, bbox, conf: float = 0.85, frame_w=640, frame_h=480) -> Detection:
    spec = CLASS_SPECS[cls]
    x, y, w, h = bbox
    return Detection(
        bbox=bbox,
        class_name=cls,
        spoken_name=spec.spoken_name,
        class_id=0,
        category=spec.category,
        confidence=conf,
        center_x=x + w / 2.0,
        center_y=y + h / 2.0,
        area_ratio=(w * h) / float(frame_w * frame_h),
        is_truncated=(x <= 4 or y <= 4 or (x + w) >= frame_w - 4 or (y + h) >= frame_h - 4),
    )


def _ctx_state(ctx: EnvironmentContext) -> ContextState:
    return ContextState(context=ctx, profile=CONTEXT_PROFILES[ctx], confidence=0.95)


def test_head_on_approaching_car_triggers_critical_ttc():
    """
    A car driving straight at the wearer barely moves in (cx, cy),
    but its bounding box expands rapidly (scale looming).
    """
    tracker = MultiObjectTracker()
    engine = ThreatEngine()
    cam = CAMERA_PROFILES["pi_cam3_standard"]
    ctx = _ctx_state(EnvironmentContext.ROAD_TRAFFIC)

    # Simulate 4 frames @ 10 FPS where car looms from 70px -> 140px tall at center
    sizes = [(270, 210, 100, 70), (260, 200, 120, 88), (248, 188, 144, 112), (232, 174, 176, 142)]
    tracks = []
    for i, box in enumerate(sizes):
        tracks, _ = tracker.update(
            detections=[_det("car", box)],
            frame_w=640,
            frame_h=480,
            camera=cam,
            context_profile=ctx.profile,
            ts=10.0 + i * 0.1,
            ego_override=EgoMotion(),
        )

    assert len(tracks) == 1
    car = tracks[0]
    assert car.is_approaching is True
    assert car.ttc_s is not None and car.ttc_s < 2.5

    assessment = engine.evaluate(tracks, ctx, depth=None)
    assert assessment.alert_priority == AlertPriority.CRITICAL
    assert assessment.primary_threat is not None
    assert "car" in assessment.primary_threat.guidance_text.lower()
    assert "stop" in assessment.primary_threat.guidance_text.lower()


def test_parked_car_on_far_side_does_not_trigger_panic():
    tracker = MultiObjectTracker()
    engine = ThreatEngine()
    cam = CAMERA_PROFILES["pi_cam3_standard"]
    ctx = _ctx_state(EnvironmentContext.OUTDOOR_WALKWAY)

    # Stationary car far on the right edge (x=540..620, height=55px -> ~12m away)
    box = (540, 220, 80, 55)
    for i in range(4):
        tracks, _ = tracker.update(
            detections=[_det("car", box)],
            frame_w=640,
            frame_h=480,
            camera=cam,
            context_profile=ctx.profile,
            ts=20.0 + i * 0.1,
            ego_override=EgoMotion(),
        )

    assessment = engine.evaluate(tracks, ctx, depth=None)
    assert assessment.alert_priority != AlertPriority.CRITICAL


def test_rapid_head_turn_suppresses_false_moving_chair():
    tracker = MultiObjectTracker()
    cam = CAMERA_PROFILES["pi_cam3_standard"]
    ctx = _ctx_state(EnvironmentContext.INDOOR_HOME)

    # Chair appears to shift 200px/sec left solely because camera panned 200px/sec right
    boxes = [(320, 220, 90, 120), (300, 220, 90, 120), (280, 220, 90, 120)]
    ego_pan = EgoMotion(dx_px_s=-200.0, dy_px_s=0.0, is_rapid_head_turn=True)
    tracks = []
    for i, box in enumerate(boxes):
        tracks, _ = tracker.update(
            detections=[_det("chair", box)],
            frame_w=640,
            frame_h=480,
            camera=cam,
            context_profile=ctx.profile,
            ts=30.0 + i * 0.1,
            ego_override=ego_pan,
        )

    assert len(tracks) == 1
    assert tracks[0].is_moving is False


def test_ultrasonic_distance_is_preserved_and_triggers_critical_reflex():
    """Ensures the v1 ultrasonic overwrite bug is completely eliminated."""
    tracker = MultiObjectTracker()
    engine = ThreatEngine(ultrasonic_critical_cm=70.0)
    cam = CAMERA_PROFILES["pi_cam3_standard"]
    ctx = _ctx_state(EnvironmentContext.INDOOR_HOME)

    # Chair dead-center; ultrasonic measures 58cm
    box = (230, 140, 180, 220)
    for i in range(2):
        tracks, _ = tracker.update(
            detections=[_det("chair", box)],
            frame_w=640,
            frame_h=480,
            camera=cam,
            context_profile=ctx.profile,
            ts=40.0 + i * 0.1,
            ultrasonic_cm=58.0,
            ego_override=EgoMotion(),
        )

    assert len(tracks) == 1
    assert tracks[0].distance_source == "ultrasonic"
    assert abs(tracks[0].distance_m - 0.58) < 0.05

    assessment = engine.evaluate(tracks, ctx, depth=None, ultrasonic_cm=58.0)
    assert assessment.alert_priority == AlertPriority.CRITICAL
    assert assessment.primary_threat.distance_source == "ultrasonic"


def test_scheduler_critical_preempts_warning_immediately():
    scheduler = AlertScheduler()
    engine = ThreatEngine()
    tracker = MultiObjectTracker()
    cam = CAMERA_PROFILES["pi_cam3_standard"]
    ctx_home = _ctx_state(EnvironmentContext.INDOOR_HOME)

    # t=50.0: Chair at 1.4m -> WARNING alert fires
    for i in range(2):
        tracks, _ = tracker.update(
            detections=[_det("chair", (240, 170, 150, 220))],
            frame_w=640,
            frame_h=480,
            camera=cam,
            context_profile=ctx_home.profile,
            ts=50.0 + i * 0.1,
            ultrasonic_cm=140.0,
            ego_override=EgoMotion(),
        )
    a_warn = engine.evaluate(tracks, ctx_home, depth=None, ultrasonic_cm=140.0)
    cmd1 = scheduler.schedule(a_warn, now=50.2)
    assert cmd1 is not None
    assert cmd1.priority == int(AlertPriority.WARNING)

    # t=50.4 (only 0.2s later!): Ultrasonic drops to 55cm -> CRITICAL MUST PREEMPT immediately!
    a_crit = engine.evaluate(tracks, ctx_home, depth=None, ultrasonic_cm=55.0)
    cmd2 = scheduler.schedule(a_crit, now=50.4)
    assert cmd2 is not None
    assert cmd2.priority == int(AlertPriority.CRITICAL)
    assert cmd2.preempt is True
    assert cmd2.earcon == "danger_stop"
