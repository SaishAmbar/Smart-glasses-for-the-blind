"""
Centralized configuration for Smart Glasses v2.
Defines camera optical profiles, environment context profiles (Home vs. Road),
COCO risk taxonomy, and hardware auto-detection (CUDA GPU with CPU fallback).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import os
from pathlib import Path
from typing import Dict, Optional, Tuple


BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
EARCONS_DIR = BASE_DIR / "server" / "audio" / "earcons"


class EnvironmentContext(str, Enum):
    """Operational environments with distinct safety profiles."""

    INDOOR_HOME = "INDOOR_HOME"
    INDOOR_PUBLIC = "INDOOR_PUBLIC"
    OUTDOOR_WALKWAY = "OUTDOOR_WALKWAY"
    ROAD_TRAFFIC = "ROAD_TRAFFIC"


class ObjectCategory(str, Enum):
    """Semantic hazard category for class-specific risk weighting."""

    VEHICLE_FAST = "VEHICLE_FAST"      # car, truck, bus, motorcycle, train
    VEHICLE_LIGHT = "VEHICLE_LIGHT"    # bicycle
    ROAD_SIGN = "ROAD_SIGN"            # traffic light, stop sign, fire hydrant
    LIVING = "LIVING"                  # person, dog, cat, cow, horse
    FURNITURE = "FURNITURE"            # chair, couch, table, bed, bench, etc.
    FLOOR_HAZARD = "FLOOR_HAZARD"      # backpack, suitcase, bottle, etc.
    STRUCTURAL = "STRUCTURAL"          # wall, pillar, curb, stairs, drop-off


class AlertPriority(int, Enum):
    """Preemptive 3-tier alert hierarchy (lower number = higher urgency)."""

    CRITICAL = 0   # Immediate collision / approaching vehicle / sonar < 70cm
    WARNING = 1    # Near obstacle / curb drop-off / moderate TTC
    INFO = 2       # Context change / traffic light state / distant awareness
    NONE = 3


@dataclass(frozen=True)
class CameraProfile:
    """Optical intrinsics profile for supported cameras."""

    name: str
    label: str
    hfov_deg: float
    ref_aspect: float = 16.0 / 9.0
    focal_scale: float = 1.0
    is_mirrored: bool = False

    def focal_length_px(self, frame_height: int) -> float:
        """Compute vertical-axis focal length in pixels for a given frame height."""
        if frame_height <= 0:
            return 500.0
        half_hfov = math.radians(self.hfov_deg) / 2.0
        half_vfov = math.atan(math.tan(half_hfov) / self.ref_aspect)
        return ((frame_height / 2.0) / math.tan(half_vfov)) * self.focal_scale


CAMERA_PROFILES: Dict[str, CameraProfile] = {
    "pi_cam3_standard": CameraProfile(
        name="pi_cam3_standard",
        label="Pi Camera Module 3 (Standard 66°)",
        hfov_deg=66.0,
        ref_aspect=16.0 / 9.0,
        is_mirrored=False,
    ),
    "pi_cam3_wide": CameraProfile(
        name="pi_cam3_wide",
        label="Pi Camera Module 3 (Wide 102°)",
        hfov_deg=102.0,
        ref_aspect=16.0 / 9.0,
        is_mirrored=False,
    ),
    "laptop_webcam": CameraProfile(
        name="laptop_webcam",
        label="Laptop Webcam (78°)",
        hfov_deg=78.0,
        ref_aspect=16.0 / 9.0,
        is_mirrored=True,
    ),
}


@dataclass(frozen=True)
class ContextProfile:
    """Context-adaptive safety thresholds for each environment."""

    context: EnvironmentContext
    display_name: str
    max_static_dist_m: float
    max_vehicle_dist_m: float
    critical_dist_m: float
    warning_dist_m: float
    caution_dist_m: float
    ttc_critical_s: float
    ttc_warning_s: float
    confirm_frames_static: int
    confirm_frames_vehicle: int
    min_conf_vehicle: float
    min_conf_static: float
    enable_traffic_lights: bool
    enable_dropoff_check: bool
    vehicle_risk_multiplier: float


CONTEXT_PROFILES: Dict[EnvironmentContext, ContextProfile] = {
    EnvironmentContext.INDOOR_HOME: ContextProfile(
        context=EnvironmentContext.INDOOR_HOME,
        display_name="Home / Indoor",
        max_static_dist_m=2.4,
        max_vehicle_dist_m=6.0,
        critical_dist_m=0.75,
        warning_dist_m=1.65,
        caution_dist_m=2.2,
        ttc_critical_s=1.8,
        ttc_warning_s=3.2,
        confirm_frames_static=2,
        confirm_frames_vehicle=1,
        min_conf_vehicle=0.40,
        min_conf_static=0.30,
        enable_traffic_lights=False,
        enable_dropoff_check=True,
        vehicle_risk_multiplier=1.4,
    ),
    EnvironmentContext.INDOOR_PUBLIC: ContextProfile(
        context=EnvironmentContext.INDOOR_PUBLIC,
        display_name="Indoor Corridor / Public",
        max_static_dist_m=3.2,
        max_vehicle_dist_m=10.0,
        critical_dist_m=0.90,
        warning_dist_m=1.90,
        caution_dist_m=2.8,
        ttc_critical_s=2.0,
        ttc_warning_s=3.5,
        confirm_frames_static=2,
        confirm_frames_vehicle=1,
        min_conf_vehicle=0.38,
        min_conf_static=0.28,
        enable_traffic_lights=False,
        enable_dropoff_check=True,
        vehicle_risk_multiplier=1.6,
    ),
    EnvironmentContext.OUTDOOR_WALKWAY: ContextProfile(
        context=EnvironmentContext.OUTDOOR_WALKWAY,
        display_name="Outdoor Sidewalk",
        max_static_dist_m=4.0,
        max_vehicle_dist_m=18.0,
        critical_dist_m=1.05,
        warning_dist_m=2.20,
        caution_dist_m=3.5,
        ttc_critical_s=2.8,
        ttc_warning_s=4.5,
        confirm_frames_static=2,
        confirm_frames_vehicle=1,
        min_conf_vehicle=0.30,
        min_conf_static=0.28,
        enable_traffic_lights=True,
        enable_dropoff_check=True,
        vehicle_risk_multiplier=2.2,
    ),
    EnvironmentContext.ROAD_TRAFFIC: ContextProfile(
        context=EnvironmentContext.ROAD_TRAFFIC,
        display_name="Road / Traffic Alert",
        max_static_dist_m=4.5,
        max_vehicle_dist_m=30.0,
        critical_dist_m=1.20,
        warning_dist_m=2.50,
        caution_dist_m=4.0,
        ttc_critical_s=3.5,
        ttc_warning_s=5.5,
        confirm_frames_static=2,
        confirm_frames_vehicle=1,
        min_conf_vehicle=0.25,
        min_conf_static=0.32,
        enable_traffic_lights=True,
        enable_dropoff_check=True,
        vehicle_risk_multiplier=3.0,
    ),
}


@dataclass(frozen=True)
class ClassSpec:
    """Real-world dimensions, spoken label, and hazard category for a COCO class."""

    spoken_name: str
    category: ObjectCategory
    height_cm: float
    width_cm: float
    base_risk: float
    context_hint: Optional[EnvironmentContext] = None
    context_weight: float = 0.0


# Full navigation taxonomy — vehicles and road infrastructure are FIRST-CLASS citizens!
CLASS_SPECS: Dict[str, ClassSpec] = {
    # Fast vehicles (highest accident risk)
    "car": ClassSpec("car", ObjectCategory.VEHICLE_FAST, 150.0, 180.0, 1.0, EnvironmentContext.ROAD_TRAFFIC, 2.2),
    "truck": ClassSpec("truck", ObjectCategory.VEHICLE_FAST, 280.0, 240.0, 1.0, EnvironmentContext.ROAD_TRAFFIC, 2.5),
    "bus": ClassSpec("bus", ObjectCategory.VEHICLE_FAST, 310.0, 250.0, 1.0, EnvironmentContext.ROAD_TRAFFIC, 2.5),
    "motorcycle": ClassSpec("motorcycle", ObjectCategory.VEHICLE_FAST, 115.0, 80.0, 0.98, EnvironmentContext.ROAD_TRAFFIC, 2.0),
    "train": ClassSpec("train", ObjectCategory.VEHICLE_FAST, 350.0, 300.0, 1.0, EnvironmentContext.ROAD_TRAFFIC, 2.5),

    # Light / silent vehicles (high sidewalk & road risk)
    "bicycle": ClassSpec("bicycle", ObjectCategory.VEHICLE_LIGHT, 105.0, 65.0, 0.90, EnvironmentContext.OUTDOOR_WALKWAY, 1.2),

    # Road infrastructure
    "traffic light": ClassSpec("traffic light", ObjectCategory.ROAD_SIGN, 80.0, 30.0, 0.55, EnvironmentContext.ROAD_TRAFFIC, 2.4),
    "stop sign": ClassSpec("stop sign", ObjectCategory.ROAD_SIGN, 75.0, 75.0, 0.55, EnvironmentContext.ROAD_TRAFFIC, 2.0),
    "fire hydrant": ClassSpec("hydrant", ObjectCategory.ROAD_SIGN, 85.0, 40.0, 0.65, EnvironmentContext.OUTDOOR_WALKWAY, 1.4),
    "parking meter": ClassSpec("pole", ObjectCategory.ROAD_SIGN, 130.0, 25.0, 0.65, EnvironmentContext.OUTDOOR_WALKWAY, 1.5),

    # Living obstacles
    "person": ClassSpec("person", ObjectCategory.LIVING, 170.0, 50.0, 0.70, None, 0.0),
    "dog": ClassSpec("dog", ObjectCategory.LIVING, 55.0, 40.0, 0.72, EnvironmentContext.OUTDOOR_WALKWAY, 0.4),
    "cat": ClassSpec("cat", ObjectCategory.LIVING, 30.0, 25.0, 0.55, None, 0.0),
    "cow": ClassSpec("cow", ObjectCategory.LIVING, 145.0, 90.0, 0.90, EnvironmentContext.OUTDOOR_WALKWAY, 1.3),
    "horse": ClassSpec("horse", ObjectCategory.LIVING, 165.0, 80.0, 0.90, EnvironmentContext.OUTDOOR_WALKWAY, 1.3),

    # Furniture / indoor obstacles
    "chair": ClassSpec("chair", ObjectCategory.FURNITURE, 90.0, 55.0, 0.62, EnvironmentContext.INDOOR_HOME, 1.0),
    "couch": ClassSpec("couch", ObjectCategory.FURNITURE, 85.0, 190.0, 0.68, EnvironmentContext.INDOOR_HOME, 1.8),
    "dining table": ClassSpec("table", ObjectCategory.FURNITURE, 75.0, 120.0, 0.70, EnvironmentContext.INDOOR_HOME, 1.6),
    "bed": ClassSpec("bed", ObjectCategory.FURNITURE, 60.0, 160.0, 0.65, EnvironmentContext.INDOOR_HOME, 2.2),
    "bench": ClassSpec("bench", ObjectCategory.FURNITURE, 80.0, 150.0, 0.68, EnvironmentContext.OUTDOOR_WALKWAY, 0.9),
    "toilet": ClassSpec("toilet", ObjectCategory.FURNITURE, 75.0, 45.0, 0.60, EnvironmentContext.INDOOR_HOME, 2.2),
    "potted plant": ClassSpec("plant", ObjectCategory.FURNITURE, 70.0, 45.0, 0.60, None, 0.0),
    "refrigerator": ClassSpec("fridge", ObjectCategory.FURNITURE, 180.0, 80.0, 0.72, EnvironmentContext.INDOOR_HOME, 2.0),
    "oven": ClassSpec("oven", ObjectCategory.FURNITURE, 90.0, 75.0, 0.68, EnvironmentContext.INDOOR_HOME, 1.8),
    "microwave": ClassSpec("microwave", ObjectCategory.FURNITURE, 35.0, 50.0, 0.45, EnvironmentContext.INDOOR_HOME, 1.6),
    "sink": ClassSpec("sink", ObjectCategory.FURNITURE, 85.0, 60.0, 0.55, EnvironmentContext.INDOOR_HOME, 1.6),
    "tv": ClassSpec("TV", ObjectCategory.FURNITURE, 65.0, 110.0, 0.55, EnvironmentContext.INDOOR_HOME, 1.6),
    "laptop": ClassSpec("laptop", ObjectCategory.FURNITURE, 25.0, 35.0, 0.35, EnvironmentContext.INDOOR_HOME, 1.2),

    # Tripping / floor hazards
    "backpack": ClassSpec("bag", ObjectCategory.FLOOR_HAZARD, 50.0, 35.0, 0.62, None, 0.0),
    "handbag": ClassSpec("bag", ObjectCategory.FLOOR_HAZARD, 35.0, 30.0, 0.55, None, 0.0),
    "suitcase": ClassSpec("suitcase", ObjectCategory.FLOOR_HAZARD, 65.0, 45.0, 0.72, None, 0.0),
    "umbrella": ClassSpec("umbrella", ObjectCategory.FLOOR_HAZARD, 90.0, 90.0, 0.55, None, 0.0),
    "skateboard": ClassSpec("skateboard", ObjectCategory.FLOOR_HAZARD, 15.0, 22.0, 0.68, EnvironmentContext.OUTDOOR_WALKWAY, 0.8),
    "bottle": ClassSpec("bottle", ObjectCategory.FLOOR_HAZARD, 26.0, 8.0, 0.40, EnvironmentContext.INDOOR_HOME, 0.3),
    "vase": ClassSpec("vase", ObjectCategory.FLOOR_HAZARD, 35.0, 18.0, 0.50, EnvironmentContext.INDOOR_HOME, 0.6),
    "scissors": ClassSpec("scissors", ObjectCategory.FLOOR_HAZARD, 20.0, 8.0, 0.45, EnvironmentContext.INDOOR_HOME, 0.5),
    "knife": ClassSpec("knife", ObjectCategory.FLOOR_HAZARD, 25.0, 5.0, 0.55, EnvironmentContext.INDOOR_HOME, 0.5),

    # Structural pseudo-classes from depth / ultrasonic / SegFormer semantic segmentation
    "wall": ClassSpec("wall", ObjectCategory.STRUCTURAL, 220.0, 200.0, 0.90),
    "obstacle": ClassSpec("obstacle", ObjectCategory.STRUCTURAL, 120.0, 80.0, 0.85),
    "overhang": ClassSpec("low overhang", ObjectCategory.STRUCTURAL, 60.0, 100.0, 0.88),
    "step_down": ClassSpec("step down", ObjectCategory.STRUCTURAL, 20.0, 120.0, 0.92),
    "curb": ClassSpec("curb", ObjectCategory.STRUCTURAL, 18.0, 120.0, 0.85),
    "stairs": ClassSpec("stairs", ObjectCategory.STRUCTURAL, 160.0, 120.0, 0.93),
    "pole": ClassSpec("pole", ObjectCategory.STRUCTURAL, 220.0, 25.0, 0.88),
    "door": ClassSpec("door", ObjectCategory.STRUCTURAL, 205.0, 90.0, 0.78),
    "fence": ClassSpec("fence", ObjectCategory.STRUCTURAL, 120.0, 150.0, 0.82),
    "water": ClassSpec("water hazard", ObjectCategory.STRUCTURAL, 20.0, 120.0, 0.86),
    "tree": ClassSpec("tree", ObjectCategory.STRUCTURAL, 220.0, 80.0, 0.80),
    "cabinet": ClassSpec("cabinet", ObjectCategory.STRUCTURAL, 150.0, 90.0, 0.72),
    "counter": ClassSpec("counter", ObjectCategory.STRUCTURAL, 95.0, 130.0, 0.72),
    "trash_bin": ClassSpec("bin", ObjectCategory.STRUCTURAL, 85.0, 45.0, 0.70),
    "box": ClassSpec("box", ObjectCategory.STRUCTURAL, 50.0, 50.0, 0.68),
    "signboard": ClassSpec("signboard", ObjectCategory.STRUCTURAL, 100.0, 80.0, 0.72),
    "road_edge": ClassSpec("road edge", ObjectCategory.STRUCTURAL, 15.0, 120.0, 0.94),
    "on_road": ClassSpec("road", ObjectCategory.STRUCTURAL, 15.0, 200.0, 0.95),
}

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]


@dataclass
class ServerConfig:
    """Runtime server configuration with automatic GPU/CPU selection."""

    host: str = "0.0.0.0"
    port: int = 8000
    camera_profile: str = "pi_cam3_standard"
    device: str = "auto"                  # "auto" | "cuda" | "cpu"
    gpu_model_name: str = "yolo11m.pt"    # Heavy accurate detector for RTX GPU
    cpu_model_name: str = "yolo11s.pt"    # Balanced detector for CPU fallback
    local_fallback_onnx: Path = field(default_factory=lambda: BASE_DIR / "yolov8n.onnx")
    local_fallback_pt: Path = field(default_factory=lambda: BASE_DIR / "yolov8n.pt")
    gpu_imgsz: int = 640
    cpu_imgsz: int = 512
    enable_depth_model: bool = True
    depth_model_id: str = "depth-anything/Depth-Anything-V2-Small-hf"
    depth_target_hz: float = 12.0
    enable_segmenter: bool = True
    segmenter_model_id: str = "nvidia/segformer-b0-finetuned-ade-512-512"
    segmenter_target_hz: float = 8.0
    scene_target_hz: float = 3.0
    ultrasonic_critical_cm: float = 70.0
    ultrasonic_warning_cm: float = 140.0
    ultrasonic_max_valid_cm: float = 360.0
    jpeg_dashboard_quality: int = 72
    default_audio_enabled: bool = True

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"

    def active_camera(self) -> CameraProfile:
        return CAMERA_PROFILES.get(self.camera_profile, CAMERA_PROFILES["pi_cam3_standard"])


def load_config_from_env() -> ServerConfig:
    """Create ServerConfig with optional environment variable overrides."""
    cfg = ServerConfig()
    cfg.host = os.getenv("SG_HOST", cfg.host)
    cfg.port = int(os.getenv("SG_PORT", str(cfg.port)))
    cfg.device = os.getenv("SG_DEVICE", cfg.device)
    cfg.camera_profile = os.getenv("SG_CAMERA_PROFILE", cfg.camera_profile)
    cfg.gpu_model_name = os.getenv("SG_GPU_MODEL", cfg.gpu_model_name)
    cfg.cpu_model_name = os.getenv("SG_CPU_MODEL", cfg.cpu_model_name)
    cfg.enable_depth_model = os.getenv("SG_ENABLE_DEPTH", "1") != "0"
    cfg.enable_segmenter = os.getenv("SG_ENABLE_SEGMENTER", "1") != "0"
    return cfg
