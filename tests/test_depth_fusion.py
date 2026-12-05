"""Verification tests for sonar-calibrated depth fusion, drop-off detection, and traffic lights."""

import numpy as np

from server.config import ServerConfig
from server.vision.depth_estimator import SonarCalibratedDepthEstimator
from server.vision.traffic_light import classify_traffic_light


def test_ultrasonic_scale_calibration_recovers_metric_depth():
    cfg = ServerConfig(enable_depth_model=False)
    est = SonarCalibratedDepthEstimator(cfg, auto_load_neural=False)

    # Synthetic inverse-depth map: true scene has wall at 2.0m in center (inv_depth=0.5),
    # and corridor at 4.0m on left/right (inv_depth=0.25) -> true scale_factor = 1.0
    rel = np.full((120, 160), 0.25, dtype=np.float32)
    rel[35:85, 55:105] = 0.50

    depth_m = est.calibrate_relative_depth(rel, ultrasonic_cm=200.0)
    assert est._calibrated is True
    center_m = float(np.median(depth_m[40:80, 60:100]))
    side_m = float(np.median(depth_m[40:80, 5:35]))
    assert abs(center_m - 2.0) < 0.05
    assert abs(side_m - 4.0) < 0.10


def test_floor_dropoff_curb_detection():
    cfg = ServerConfig(enable_depth_model=False)
    est = SonarCalibratedDepthEstimator(cfg, auto_load_neural=False)

    # Build metric depth map (120x160) with flat floor at 1.4m at bottom (rows 95..119)
    # and an abrupt drop-off to 3.2m right ahead (rows 80..94)
    depth_m = np.full((120, 160), 4.0, dtype=np.float32)
    depth_m[80:95, :] = 3.2
    depth_m[95:120, :] = 1.4

    # Needs 2 consecutive frames to confirm drop-off (anti-flicker guard)
    a1 = est.analyze_metric_depth_map(depth_m)
    a2 = est.analyze_metric_depth_map(depth_m)
    assert a2.dropoff_hazard is not None
    assert a2.dropoff_hazard["class_name"] == "step_down"


def test_traffic_light_color_classifier():
    # Create synthetic dark housing with bright RED bulb in top third (BGR format)
    img = np.zeros((120, 60, 3), dtype=np.uint8)
    img[15:35, 20:40] = (10, 15, 250)  # Pure bright red in BGR
    state, conf = classify_traffic_light(img, (0, 0, 60, 120))
    assert state == "RED"
    assert conf >= 0.4

    # Bright GREEN bulb in bottom third
    img_g = np.zeros((120, 60, 3), dtype=np.uint8)
    img_g[85:105, 20:40] = (40, 245, 20)
    state_g, conf_g = classify_traffic_light(img_g, (0, 0, 60, 120))
    assert state_g == "GREEN"
    assert conf_g >= 0.4
