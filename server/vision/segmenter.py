"""
Async Pixel-Level Semantic Segmenter (SegFormer-B0 ADE20K — 150 Indoor + Outdoor Classes).

Closes the biggest gap of plain YOLO object detection by understanding SURFACES and
NON-COCO STRUCTURAL HAZARDS:
  1. Walkable surface under the wearer's feet:
       - FOOTPATH (sidewalk / path) vs. ROAD vs. INDOOR_FLOOR vs. STAIRS
       - Detects when the user is walking on a footpath next to a busy road
       - Detects footpath-to-road drift ("Road edge on right, keep left on footpath")
       - Detects stepping onto an active road ("On road, move left to footpath")
  2. Named structural obstacles fused with sonar-calibrated metric depth:
       - stairs / stairway / step / escalator
       - pole / streetlight / column (pillar)
       - wall, door / screen door, fence / railing, signboard
       - water / river / pool (puddles & water hazards)
       - tree (trunks & low overhangs), cabinet, counter, trash bin (ashcan), box

Runs asynchronously on its own GPU worker thread (~5-8 ms on RTX 5060 FP16, ~8-10 Hz),
adding ZERO blocking latency to the 30 FPS YOLO11m detection loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import threading
import time
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from server.config import ServerConfig
from server.vision.depth_estimator import DepthAnalysis, SonarCalibratedDepthEstimator

logger = logging.getLogger("smart_glasses.segmenter")


# Verified ADE20K class IDs (from nvidia/segformer-b0-finetuned-ade-512-512 id2label)
ADE_FOOTPATH_IDS: Set[int] = {11, 52}                  # sidewalk, path
ADE_ROAD_IDS: Set[int] = {6}                           # road
ADE_INDOOR_FLOOR_IDS: Set[int] = {3, 28}               # floor, rug
ADE_CEILING_IDS: Set[int] = {5}                        # ceiling
ADE_SKY_IDS: Set[int] = {2}                            # sky
ADE_BUILDING_IDS: Set[int] = {1, 48}                   # building, skyscraper
ADE_WALL_IDS: Set[int] = {0}                           # wall
ADE_STAIRS_IDS: Set[int] = {53, 59, 96, 121}           # stairs, stairway, escalator, step
ADE_DOOR_IDS: Set[int] = {14, 58}                      # door, screen door
ADE_POLE_IDS: Set[int] = {42, 87, 93}                  # column/pillar, streetlight, pole
ADE_FENCE_IDS: Set[int] = {32, 38}                     # fence, railing
ADE_WATER_IDS: Set[int] = {21, 60, 109, 113}           # water, river, swimming pool, waterfall
ADE_TREE_IDS: Set[int] = {4}                           # tree
ADE_CABINET_IDS: Set[int] = {10}                       # cabinet
ADE_COUNTER_IDS: Set[int] = {45, 70}                   # counter, countertop
ADE_BIN_IDS: Set[int] = {138}                          # ashcan / trash bin
ADE_BOX_IDS: Set[int] = {41}                           # box
ADE_SIGNBOARD_IDS: Set[int] = {43}                     # signboard


@dataclass
class StructuralHazard:
    """Named non-YOLO hazard extracted from semantic segmentation + depth fusion."""

    class_name: str               # stairs | pole | wall | door | fence | water | tree | cabinet | counter | trash_bin | box | signboard
    spoken_name: str
    bbox: Tuple[float, float, float, float]  # (x, y, w, h) in original frame pixels
    center_x: float
    center_y: float
    area_ratio: float
    direction: str                # LEFT | CENTER | RIGHT
    stereo_pan: float             # -1.0 .. +1.0
    distance_m: float
    distance_source: str          # ultrasonic | depth_calibrated | depth_est | seg_ground
    confidence: float = 0.85


@dataclass
class SegmentationAnalysis:
    """Outputs of a single SegFormer semantic segmentation pass."""

    label_map: Optional[np.ndarray] = None           # H_s x W_s uint8 ADE20K class IDs
    is_ready: bool = False

    # Surface under & beside the wearer's feet (bottom 32% of frame)
    surface_under_feet: str = "UNKNOWN"              # FOOTPATH | ROAD | INDOOR_FLOOR | STAIRS | WATER | UNKNOWN
    road_adjacent_side: Optional[str] = None         # LEFT | RIGHT | BOTH | None
    footpath_side: Optional[str] = None              # LEFT | RIGHT | None (escape direction when on road!)
    footpath_drift_side: Optional[str] = None        # LEFT | RIGHT | None (road encroaching while on footpath)

    # Whole-frame semantic coverage ratios (fed into ContextEngine!)
    footpath_ratio: float = 0.0
    road_ratio: float = 0.0
    indoor_floor_ratio: float = 0.0
    ceiling_ratio: float = 0.0
    wall_ratio: float = 0.0
    sky_ratio: float = 0.0
    building_ratio: float = 0.0
    stairs_ratio: float = 0.0

    # Depth-fused named structural obstacles (stairs, poles, doors, walls, fences, water, etc.)
    structural_hazards: List[StructuralHazard] = field(default_factory=list)

    timestamp: float = 0.0
    inference_ms: float = 0.0


# Specification table: (class_name, spoken_name, ade_ids, min_area_ratio, y_range_frac, require_close_depth)
_HAZARD_SPECS: List[Tuple[str, str, Set[int], float, Tuple[float, float], bool]] = [
    ("stairs",    "stairs",       ADE_STAIRS_IDS,    0.018, (0.35, 0.96), False),
    ("pole",      "pole",         ADE_POLE_IDS,      0.008, (0.14, 0.92), True),
    ("water",     "water hazard", ADE_WATER_IDS,     0.025, (0.48, 0.96), False),
    ("fence",     "fence",        ADE_FENCE_IDS,     0.022, (0.25, 0.92), True),
    ("door",      "door",         ADE_DOOR_IDS,      0.045, (0.15, 0.92), True),
    ("wall",      "wall",         ADE_WALL_IDS,      0.160, (0.18, 0.88), True),
    ("tree",      "tree",         ADE_TREE_IDS,      0.035, (0.12, 0.86), True),
    ("cabinet",   "cabinet",      ADE_CABINET_IDS,   0.040, (0.22, 0.92), True),
    ("counter",   "counter",      ADE_COUNTER_IDS,   0.040, (0.35, 0.94), True),
    ("trash_bin", "bin",          ADE_BIN_IDS,       0.015, (0.35, 0.95), True),
    ("box",       "box",          ADE_BOX_IDS,       0.018, (0.40, 0.95), True),
    ("signboard", "signboard",    ADE_SIGNBOARD_IDS, 0.018, (0.14, 0.80), True),
]


class SemanticSegmenter:
    """Async SegFormer-B0 ADE20K worker extracting surface context and named structural hazards."""

    def __init__(self, cfg: ServerConfig, auto_load: bool = True):
        self.cfg = cfg
        self.device = cfg.resolved_device()
        self._processor = None
        self._model = None
        self._ready = False

        self._lock = threading.Lock()
        self._pending_frame: Optional[np.ndarray] = None
        self._pending_depth: Optional[DepthAnalysis] = None
        self._pending_sonar_cm: Optional[float] = None
        self._pending_mirrored: bool = False
        self._latest = SegmentationAnalysis()

        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

        if auto_load and cfg.enable_segmenter:
            threading.Thread(target=self._try_load_model, daemon=True, name="segformer-loader").start()

    def _try_load_model(self) -> None:
        try:
            import torch
            from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

            logger.info("Loading SegFormer ADE20K (%s) on %s...", self.cfg.segmenter_model_id, self.device)
            processor = AutoImageProcessor.from_pretrained(self.cfg.segmenter_model_id)
            model = SegformerForSemanticSegmentation.from_pretrained(self.cfg.segmenter_model_id)
            model.eval()
            if self.device == "cuda":
                model = model.to("cuda").half()
            else:
                model = model.to("cpu")

            self._processor = processor
            self._model = model
            self._ready = True
            logger.info("SegFormer ADE20K ready on %s (150 indoor/outdoor classes)", self.device)
        except Exception as exc:
            logger.warning("SegFormer unavailable (%s). Continuing with YOLO + Depth.", exc)
            self._ready = False

    def start_async(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True, name="segformer-worker")
        self._worker.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker is not None:
            self._worker.join(timeout=1.5)

    def submit_frame(
        self,
        frame_bgr: np.ndarray,
        depth: Optional[DepthAnalysis],
        ultrasonic_cm: Optional[float],
        is_mirrored: bool = False,
    ) -> None:
        with self._lock:
            self._pending_frame = frame_bgr
            self._pending_depth = depth
            self._pending_sonar_cm = ultrasonic_cm
            self._pending_mirrored = is_mirrored

    def get_latest(self) -> SegmentationAnalysis:
        with self._lock:
            return self._latest

    def _worker_loop(self) -> None:
        min_period = 1.0 / max(self.cfg.segmenter_target_hz, 1.0)
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            with self._lock:
                frame = self._pending_frame
                depth = self._pending_depth
                sonar_cm = self._pending_sonar_cm
                mirrored = self._pending_mirrored
                self._pending_frame = None

            if frame is not None and self._ready and self._model is not None:
                try:
                    analysis = self.analyze_frame_sync(frame, depth, sonar_cm, is_mirrored=mirrored)
                    with self._lock:
                        self._latest = analysis
                except Exception as exc:
                    logger.debug("SegFormer worker error: %s", exc)

            sleep_s = min_period - (time.perf_counter() - t0)
            if sleep_s > 0.002:
                self._stop_event.wait(sleep_s)

    def analyze_frame_sync(
        self,
        frame_bgr: np.ndarray,
        depth: Optional[DepthAnalysis] = None,
        ultrasonic_cm: Optional[float] = None,
        is_mirrored: bool = False,
    ) -> SegmentationAnalysis:
        """Run SegFormer inference and extract footpath/road surface state & structural hazards."""
        t0 = time.perf_counter()
        if not self._ready or self._model is None or frame_bgr is None or frame_bgr.size == 0:
            return SegmentationAnalysis(timestamp=time.time())

        import torch
        from PIL import Image

        fh, fw = frame_bgr.shape[:2]
        # Downscale cleanly before SegFormer for ~5-8ms RTX 5060 inference
        in_w = 384 if self.device == "cuda" else 256
        in_h = max(128, int(round(fh * (in_w / max(fw, 1)))))
        small_rgb = cv2.cvtColor(cv2.resize(frame_bgr, (in_w, in_h)), cv2.COLOR_BGR2RGB)

        inputs = self._processor(images=Image.fromarray(small_rgb), return_tensors="pt")
        if self.device == "cuda":
            inputs = {k: v.to("cuda").half() for k, v in inputs.items()}
        else:
            inputs = {k: v.to("cpu") for k, v in inputs.items()}

        with torch.no_grad():
            logits = self._model(**inputs).logits  # [1, 150, H/4, W/4]
            # Argmax at native 128x128 logit resolution (fast & crisp, no giant upsample needed)
            label_map = logits.argmax(dim=1).squeeze(0).to(torch.uint8).cpu().numpy()

        analysis = self.analyze_mask(
            label_map=label_map,
            frame_w=fw,
            frame_h=fh,
            depth=depth,
            ultrasonic_cm=ultrasonic_cm,
            is_mirrored=is_mirrored,
        )
        analysis.timestamp = time.time()
        analysis.inference_ms = (time.perf_counter() - t0) * 1000.0
        return analysis

    @classmethod
    def analyze_mask(
        cls,
        label_map: np.ndarray,
        frame_w: int,
        frame_h: int,
        depth: Optional[DepthAnalysis] = None,
        ultrasonic_cm: Optional[float] = None,
        is_mirrored: bool = False,
    ) -> SegmentationAnalysis:
        """
        Pure geometric & semantic analysis on a uint8 ADE20K label map.
        Separated from neural inference so unit tests can validate every scenario deterministically.
        """
        sh, sw = label_map.shape[:2]
        total_px = float(max(sh * sw, 1))

        def mask_of(id_set: Set[int]) -> np.ndarray:
            if len(id_set) == 1:
                return label_map == next(iter(id_set))
            return np.isin(label_map, list(id_set))

        m_foot = mask_of(ADE_FOOTPATH_IDS)
        m_road = mask_of(ADE_ROAD_IDS)
        m_floor = mask_of(ADE_INDOOR_FLOOR_IDS)
        m_ceil = mask_of(ADE_CEILING_IDS)
        m_wall = mask_of(ADE_WALL_IDS)
        m_sky = mask_of(ADE_SKY_IDS)
        m_bldg = mask_of(ADE_BUILDING_IDS)
        m_stairs = mask_of(ADE_STAIRS_IDS)
        m_water = mask_of(ADE_WATER_IDS)

        # ── 1. Surface Under Feet & Footpath-vs-Road Drift Analysis (bottom 32% of frame) ──
        y_feet = int(sh * 0.68)
        x_l = int(sw * 0.33)
        x_r = int(sw * 0.67)

        def frac(mask: np.ndarray, y1: int, y2: int, x1: int, x2: int) -> float:
            sub = mask[y1:y2, x1:x2]
            return float(np.mean(sub)) if sub.size else 0.0

        c_foot = frac(m_foot, y_feet, sh, x_l, x_r)
        c_road = frac(m_road, y_feet, sh, x_l, x_r)
        c_floor = frac(m_floor, y_feet, sh, x_l, x_r)
        c_stairs = frac(m_stairs, y_feet, sh, x_l, x_r)
        c_water = frac(m_water, y_feet, sh, x_l, x_r)

        l_road = frac(m_road, y_feet, sh, 0, x_l)
        r_road = frac(m_road, y_feet, sh, x_r, sw)
        l_foot = frac(m_foot, y_feet, sh, 0, x_l)
        r_foot = frac(m_foot, y_feet, sh, x_r, sw)

        if is_mirrored:
            l_road, r_road = r_road, l_road
            l_foot, r_foot = r_foot, l_foot

        if c_stairs >= 0.16:
            surface_under_feet = "STAIRS"
        elif c_water >= 0.22:
            surface_under_feet = "WATER"
        elif c_road >= 0.25 and c_road > c_foot * 1.1:
            surface_under_feet = "ROAD"
        elif c_foot >= 0.18:
            surface_under_feet = "FOOTPATH"
        elif c_floor >= 0.20:
            surface_under_feet = "INDOOR_FLOOR"
        else:
            surface_under_feet = "UNKNOWN"

        road_adjacent_side: Optional[str] = None
        if l_road >= 0.16 and r_road >= 0.16:
            road_adjacent_side = "BOTH"
        elif l_road >= 0.16:
            road_adjacent_side = "LEFT"
        elif r_road >= 0.16:
            road_adjacent_side = "RIGHT"

        footpath_side: Optional[str] = None
        if surface_under_feet == "ROAD":
            if l_foot >= 0.14 and l_foot >= r_foot:
                footpath_side = "LEFT"
            elif r_foot >= 0.14:
                footpath_side = "RIGHT"

        # Detect drifting off the footpath toward an adjacent road edge
        footpath_drift_side: Optional[str] = None
        if surface_under_feet == "FOOTPATH":
            # Check inner-edge bands right beside the wearer's center walking lane
            near_l_road = frac(m_road, y_feet, sh, int(sw * 0.15), int(sw * 0.44))
            near_r_road = frac(m_road, y_feet, sh, int(sw * 0.56), int(sw * 0.85))
            if is_mirrored:
                near_l_road, near_r_road = near_r_road, near_l_road
            if near_l_road >= 0.22 and near_l_road > near_r_road:
                footpath_drift_side = "LEFT"
            elif near_r_road >= 0.22:
                footpath_drift_side = "RIGHT"

        # ── 2. Named Non-YOLO Structural Hazards Fused with Depth / Sonar ──
        hazards: List[StructuralHazard] = []
        depth_map = depth.depth_map_m if depth is not None else None
        is_cal = depth.is_sonar_calibrated if depth is not None else False
        sx = frame_w / float(max(sw, 1))
        sy = frame_h / float(max(sh, 1))

        for cls_name, spoken, id_set, min_area, (y_lo_f, y_hi_f), require_close in _HAZARD_SPECS:
            raw_m = mask_of(id_set)
            # Restrict to forward walking corridor (10%-90% horizontally, class vertical band)
            y1, y2 = int(sh * y_lo_f), int(sh * y_hi_f)
            x1, x2 = int(sw * 0.08), int(sw * 0.92)
            roi = raw_m[y1:y2, x1:x2]
            if not np.any(roi):
                continue

            num_lbl, comp_map, stats, centroids = cv2.connectedComponentsWithStats(roi.astype(np.uint8), connectivity=8)
            if num_lbl <= 1:
                continue

            # Pick the most prominent connected region in the forward corridor
            best_comp = None
            best_score = -1.0
            for cid in range(1, num_lbl):
                area = float(stats[cid, cv2.CC_STAT_AREA])
                area_ratio = area / total_px
                if area_ratio < min_area:
                    continue
                cx_roi = float(centroids[cid, 0]) + x1
                center_bias = 1.0 - abs((cx_roi / max(sw, 1)) - 0.5) * 1.2
                score = area_ratio * max(0.3, center_bias)
                if score > best_score:
                    best_score = score
                    best_comp = (cid, area_ratio)

            if best_comp is None:
                continue

            cid, area_ratio = best_comp
            bx_s = float(stats[cid, cv2.CC_STAT_LEFT] + x1)
            by_s = float(stats[cid, cv2.CC_STAT_TOP] + y1)
            bw_s = float(stats[cid, cv2.CC_STAT_WIDTH])
            bh_s = float(stats[cid, cv2.CC_STAT_HEIGHT])

            bbox = (bx_s * sx, by_s * sy, bw_s * sx, bh_s * sy)
            cx = bbox[0] + bbox[2] * 0.5
            cy = bbox[1] + bbox[3] * 0.5

            norm_x = cx / max(frame_w, 1.0)
            if is_mirrored:
                norm_x = 1.0 - norm_x
            pan = float(np.clip((norm_x - 0.5) * 2.0, -1.0, 1.0))
            direction = "LEFT" if norm_x < 0.34 else ("RIGHT" if norm_x > 0.66 else "CENTER")

            # Fuse metric distance: Sonar (center) -> Sonar-Calibrated Depth -> Uncalibrated Depth -> Ground contact est
            dist_m: Optional[float] = None
            dist_src = "seg_ground"

            if (
                ultrasonic_cm is not None
                and 5.0 < ultrasonic_cm <= 360.0
                and direction == "CENTER"
                and cls_name in ("wall", "door", "pole", "fence", "cabinet", "counter", "tree", "box", "trash_bin")
            ):
                dist_m = ultrasonic_cm / 100.0
                dist_src = "ultrasonic"
            elif depth_map is not None:
                d_val = SonarCalibratedDepthEstimator.sample_box_distance_m(depth_map, bbox, frame_w, frame_h)
                if d_val is not None:
                    dist_m = d_val
                    dist_src = "depth_calibrated" if is_cal else "depth_est"

            if dist_m is None:
                # Conservative ground-contact heuristic from bottom pixel edge (lower in frame = closer)
                y_bot_frac = (bbox[1] + bbox[3]) / max(frame_h, 1.0)
                dist_m = float(np.clip((1.05 - y_bot_frac) * 5.2, 0.55, 5.0))
                dist_src = "seg_ground"

            # Walls/doors/cabinets far across the room (>2.6m) are background, not obstacles!
            if require_close and dist_m > 2.8:
                continue

            hazards.append(
                StructuralHazard(
                    class_name=cls_name,
                    spoken_name=spoken,
                    bbox=bbox,
                    center_x=cx,
                    center_y=cy,
                    area_ratio=area_ratio,
                    direction=direction,
                    stereo_pan=round(pan, 2),
                    distance_m=round(dist_m, 2),
                    distance_source=dist_src,
                )
            )

        return SegmentationAnalysis(
            label_map=label_map,
            is_ready=True,
            surface_under_feet=surface_under_feet,
            road_adjacent_side=road_adjacent_side,
            footpath_side=footpath_side,
            footpath_drift_side=footpath_drift_side,
            footpath_ratio=round(float(np.mean(m_foot)), 3),
            road_ratio=round(float(np.mean(m_road)), 3),
            indoor_floor_ratio=round(float(np.mean(m_floor)), 3),
            ceiling_ratio=round(float(np.mean(m_ceil)), 3),
            wall_ratio=round(float(np.mean(m_wall)), 3),
            sky_ratio=round(float(np.mean(m_sky)), 3),
            building_ratio=round(float(np.mean(m_bldg)), 3),
            stairs_ratio=round(float(np.mean(m_stairs)), 3),
            structural_hazards=hazards,
        )

    @staticmethod
    def colorize_mask(label_map: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        """Render a clean BGR semantic overlay highlighting footpath, road, stairs, poles, walls, doors."""
        sh, sw = label_map.shape[:2]
        lut = np.full((256, 3), (30, 35, 45), dtype=np.uint8)  # muted dark slate default

        for i in ADE_FOOTPATH_IDS:
            lut[i] = (80, 220, 90)       # Emerald green = Footpath / Sidewalk
        for i in ADE_ROAD_IDS:
            lut[i] = (50, 50, 235)       # Vivid Red = Active Road
        for i in ADE_INDOOR_FLOOR_IDS:
            lut[i] = (170, 185, 80)      # Teal = Indoor Floor
        for i in ADE_STAIRS_IDS:
            lut[i] = (0, 220, 255)       # Bright Yellow = Stairs / Steps
        for i in ADE_POLE_IDS:
            lut[i] = (0, 140, 255)       # Vivid Orange = Pole / Pillar
        for i in ADE_DOOR_IDS:
            lut[i] = (230, 110, 220)     # Magenta = Door
        for i in ADE_FENCE_IDS:
            lut[i] = (0, 165, 220)       # Amber = Fence / Railing
        for i in ADE_WATER_IDS:
            lut[i] = (240, 140, 20)      # Deep Blue = Water Hazard
        for i in ADE_WALL_IDS:
            lut[i] = (130, 95, 70)       # Slate Blue = Wall
        for i in ADE_SKY_IDS:
            lut[i] = (200, 165, 90)      # Sky Blue
        for i in ADE_TREE_IDS:
            lut[i] = (45, 135, 55)       # Forest Green

        colored = lut[label_map]
        return cv2.resize(colored, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
