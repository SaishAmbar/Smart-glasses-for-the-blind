"""
Traffic Light Color State Analyzer.
Crops detected 'traffic light' bounding boxes and determines RED / YELLOW / GREEN state
using HSV color masks weighted by vertical bulb position (top=red, mid=yellow, bot=green).
"""

from __future__ import annotations

from typing import Tuple
import cv2
import numpy as np


def classify_traffic_light(
    frame_bgr: np.ndarray,
    bbox: Tuple[float, float, float, float],
) -> Tuple[str, float]:
    """
    Classify the lit bulb color of a detected traffic light.
    Returns (state, confidence) where state is 'RED', 'YELLOW', 'GREEN', or 'UNKNOWN'.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return "UNKNOWN", 0.0

    h_img, w_img = frame_bgr.shape[:2]
    x, y, bw, bh = bbox
    if bw < 8 or bh < 14:
        return "UNKNOWN", 0.0

    # Trim outer 12% margin to focus on the bulb housing
    x1 = int(max(0, min(w_img - 1, x + bw * 0.12)))
    x2 = int(max(x1 + 1, min(w_img, x + bw * 0.88)))
    y1 = int(max(0, min(h_img - 1, y + bh * 0.08)))
    y2 = int(max(y1 + 1, min(h_img, y + bh * 0.92)))

    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0 or roi.shape[0] < 6 or roi.shape[1] < 4:
        return "UNKNOWN", 0.0

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    rh = hsv.shape[0]
    third = max(rh // 3, 1)

    # High brightness & saturation masks for illuminated LEDs/bulbs
    red_mask = (
        (((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 166)) & (hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 140))
    )
    yellow_mask = (
        (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] >= 110) & (hsv[:, :, 2] >= 150)
    )
    green_mask = (
        (hsv[:, :, 0] >= 42) & (hsv[:, :, 0] <= 98) & (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 130)
    )

    # Weight bulbs in their canonical vertical zones (still works for horizontal lights with 0.6x fallback)
    red_score = float(np.mean(red_mask[:third, :])) * 1.4 + float(np.mean(red_mask)) * 0.6
    yellow_score = float(np.mean(yellow_mask[third : 2 * third, :])) * 1.4 + float(np.mean(yellow_mask)) * 0.6
    green_score = float(np.mean(green_mask[2 * third :, :])) * 1.4 + float(np.mean(green_mask)) * 0.6

    scores = {"RED": red_score, "YELLOW": yellow_score, "GREEN": green_score}
    best_state = max(scores, key=scores.get)
    best_val = scores[best_state]

    if best_val < 0.045:
        return "UNKNOWN", 0.0

    total = max(red_score + yellow_score + green_score, 1e-6)
    conf = min(1.0, (best_val / total) * min(1.0, best_val / 0.12))
    return best_state, round(conf, 2)
