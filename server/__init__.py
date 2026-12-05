"""Smart Glasses v2 — Context-Aware Real-Time Obstacle & Traffic Safety Engine."""

import os
from pathlib import Path

# Keep Ultralytics config inside the workspace to avoid AppData permission issues
_CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "ultralytics"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_CACHE_DIR))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
