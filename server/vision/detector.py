"""
Heavy Object Detector — YOLO11m/l (CUDA FP16) with fast CPU/ONNX fallback.
Includes full 80-class COCO risk taxonomy with vehicles and road infrastructure enabled.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from server.config import (
    CLASS_SPECS,
    COCO_CLASSES,
    ObjectCategory,
    ServerConfig,
)

logger = logging.getLogger("smart_glasses.detector")


@dataclass
class Detection:
    """Single object detection in pixel coordinates."""

    bbox: Tuple[float, float, float, float]   # (x, y, w, h)
    class_name: str
    spoken_name: str
    class_id: int
    category: ObjectCategory
    confidence: float
    center_x: float
    center_y: float
    area_ratio: float
    is_truncated: bool


class HeavyObjectDetector:
    """
    High-accuracy object detector designed for real-time assistive navigation.

    Backend priority:
      1. Ultralytics PyTorch on CUDA FP16 (YOLO11m / YOLO11l) — ~12-18ms on RTX GPU
      2. Ultralytics PyTorch on CPU (YOLO11s / local yolov8n.pt)
      3. Direct ONNX Runtime (local yolov8n.onnx) — fast zero-download offline fallback
    """

    def __init__(self, cfg: ServerConfig):
        self.cfg = cfg
        self.device = cfg.resolved_device()
        self.imgsz = cfg.gpu_imgsz if self.device == "cuda" else cfg.cpu_imgsz
        self.backend = "uninitialized"
        self.model_label = "none"
        self._yolo_model = None
        self._ort_session = None
        self._ort_input_name = None
        self._ort_input_size = 640
        self._load_model()

    def _load_model(self) -> None:
        # Try Ultralytics first (CUDA GPU uses YOLO11m; CPU tries YOLO11s or local .pt)
        target_name = self.cfg.gpu_model_name if self.device == "cuda" else self.cfg.cpu_model_name
        candidates: List[str] = [target_name]
        if self.cfg.local_fallback_pt.exists():
            candidates.append(str(self.cfg.local_fallback_pt))

        # On CPU, if local ONNX exists and target_name isn't downloaded locally yet,
        # prefer ONNX Runtime if download fails or offline.
        try:
            from ultralytics import YOLO

            for candidate in candidates:
                try:
                    # Only auto-download if it's a named model or exists locally
                    logger.info("Loading YOLO model '%s' on %s...", candidate, self.device)
                    model = YOLO(candidate)
                    # Warmup pass so first real frame has zero JIT latency
                    dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
                    model.predict(
                        dummy,
                        imgsz=self.imgsz,
                        device=0 if self.device == "cuda" else "cpu",
                        half=(self.device == "cuda"),
                        verbose=False,
                        conf=0.25,
                    )
                    self._yolo_model = model
                    self.backend = f"ultralytics-{self.device}"
                    self.model_label = Path(candidate).stem
                    logger.info("Detector ready: %s (%s, imgsz=%d)", self.model_label, self.backend, self.imgsz)
                    return
                except Exception as exc:
                    logger.warning("Could not load '%s' via Ultralytics: %s", candidate, exc)
        except Exception as exc:
            logger.warning("Ultralytics unavailable (%s), trying ONNX Runtime fallback", exc)

        # Fallback: direct ONNX Runtime on local yolov8n.onnx
        if self.cfg.local_fallback_onnx.exists():
            self._load_onnx(self.cfg.local_fallback_onnx)
            return

        raise RuntimeError(
            "No object detection model could be loaded. Check internet connection or place a YOLO .pt/.onnx model in workspace."
        )

    def _load_onnx(self, onnx_path: Path) -> None:
        import onnxruntime as ort

        providers = ort.get_available_providers()
        preferred = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if p in providers]
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._ort_session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=preferred or ["CPUExecutionProvider"])
        inp = self._ort_session.get_inputs()[0]
        self._ort_input_name = inp.name
        if len(inp.shape) == 4 and isinstance(inp.shape[2], int):
            self._ort_input_size = int(inp.shape[2])
        self.backend = f"onnxruntime-{self._ort_session.get_providers()[0]}"
        self.model_label = onnx_path.stem
        logger.info("Detector ready via ONNX: %s (%s)", self.model_label, self.backend)

    def detect(
        self,
        frame_bgr: np.ndarray,
        base_conf: float = 0.22,
        iou_thresh: float = 0.45,
    ) -> Tuple[List[Detection], float]:
        """Run object detection on a BGR frame. Returns (detections, inference_ms)."""
        t0 = time.perf_counter()
        if frame_bgr is None or frame_bgr.size == 0:
            return [], 0.0

        h_img, w_img = frame_bgr.shape[:2]

        if self._yolo_model is not None:
            raw = self._detect_ultralytics(frame_bgr, base_conf, iou_thresh)
        else:
            raw = self._detect_onnx(frame_bgr, base_conf, iou_thresh)

        detections: List[Detection] = []
        edge_px = 4.0
        frame_area = float(max(w_img * h_img, 1))

        for x1, y1, x2, y2, score, cls_id in raw:
            if cls_id < 0 or cls_id >= len(COCO_CLASSES):
                continue
            cls_name = COCO_CLASSES[cls_id]
            spec = CLASS_SPECS.get(cls_name)
            if spec is None:
                continue

            x1c = float(max(0.0, min(w_img - 1.0, x1)))
            y1c = float(max(0.0, min(h_img - 1.0, y1)))
            x2c = float(max(x1c + 1.0, min(float(w_img), x2)))
            y2c = float(max(y1c + 1.0, min(float(h_img), y2)))
            bw = x2c - x1c
            bh = y2c - y1c
            area_ratio = (bw * bh) / frame_area

            # Dynamic confidence floor: allow lower score for very large/close cropped obstacles
            min_score = 0.16 if area_ratio >= 0.14 else base_conf
            if score < min_score:
                continue

            is_truncated = (
                x1c <= edge_px
                or y1c <= edge_px
                or x2c >= (w_img - edge_px)
                or y2c >= (h_img - edge_px)
            )

            detections.append(
                Detection(
                    bbox=(x1c, y1c, bw, bh),
                    class_name=cls_name,
                    spoken_name=spec.spoken_name,
                    class_id=cls_id,
                    category=spec.category,
                    confidence=float(score),
                    center_x=x1c + bw * 0.5,
                    center_y=y1c + bh * 0.5,
                    area_ratio=area_ratio,
                    is_truncated=is_truncated,
                )
            )

        infer_ms = (time.perf_counter() - t0) * 1000.0
        return detections, infer_ms

    def _detect_ultralytics(
        self, frame_bgr: np.ndarray, base_conf: float, iou_thresh: float
    ) -> List[Tuple[float, float, float, float, float, int]]:
        results = self._yolo_model.predict(
            frame_bgr,
            imgsz=self.imgsz,
            device=0 if self.device == "cuda" else "cpu",
            half=(self.device == "cuda"),
            conf=min(base_conf, 0.16),
            iou=iou_thresh,
            verbose=False,
        )
        out: List[Tuple[float, float, float, float, float, int]] = []
        if not results:
            return out
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return out

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        for i in range(len(clss)):
            out.append((xyxy[i, 0], xyxy[i, 1], xyxy[i, 2], xyxy[i, 3], float(confs[i]), int(clss[i])))
        return out

    def _detect_onnx(
        self, frame_bgr: np.ndarray, base_conf: float, iou_thresh: float
    ) -> List[Tuple[float, float, float, float, float, int]]:
        h_img, w_img = frame_bgr.shape[:2]
        sz = self._ort_input_size

        # Letterbox resize preserving aspect ratio (eliminates distortion on wide/tall objects)
        scale = min(sz / w_img, sz / h_img)
        nw, nh = int(round(w_img * scale)), int(round(h_img * scale))
        pad_x = (sz - nw) // 2
        pad_y = (sz - nh) // 2

        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((sz, sz, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[None, ...]  # [1, 3, H, W]

        outputs = self._ort_session.run(None, {self._ort_input_name: blob})
        pred = outputs[0]
        if pred.ndim == 3:
            pred = pred[0]
        # YOLOv8/11 ONNX shape is [84, 8400] -> transpose to [8400, 84]
        if pred.shape[0] == 84 and pred.shape[1] != 84:
            pred = pred.T

        scores_mat = pred[:, 4:]
        cls_ids = np.argmax(scores_mat, axis=1)
        scores = scores_mat[np.arange(len(pred)), cls_ids]

        floor = min(base_conf, 0.16)
        mask = scores >= floor
        if not np.any(mask):
            return []

        boxes_xywh = pred[mask, :4]
        scores = scores[mask]
        cls_ids = cls_ids[mask]

        cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
        x1 = (cx - bw * 0.5 - pad_x) / scale
        y1 = (cy - bh * 0.5 - pad_y) / scale
        x2 = (cx + bw * 0.5 - pad_x) / scale
        y2 = (cy + bh * 0.5 - pad_y) / scale

        # Per-class OpenCV NMS
        out: List[Tuple[float, float, float, float, float, int]] = []
        for cls_id in np.unique(cls_ids):
            idx = np.where(cls_ids == cls_id)[0]
            nms_boxes = [[float(x1[i]), float(y1[i]), float(x2[i] - x1[i]), float(y2[i] - y1[i])] for i in idx]
            nms_scores = [float(scores[i]) for i in idx]
            keep = cv2.dnn.NMSBoxes(nms_boxes, nms_scores, floor, iou_thresh)
            if len(keep) == 0:
                continue
            for k in np.array(keep).flatten():
                i = idx[int(k)]
                out.append((float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i]), float(scores[i]), int(cls_id)))
        return out
