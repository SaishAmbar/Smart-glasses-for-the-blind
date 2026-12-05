# NeuroLens — Implementation Plan v2

## Overview of Problems & Fixes

---

## 1. Pi Camera Too Zoomed In

**Root cause:** `picamera2` defaults to a center-cropped region of the sensor instead of the full FOV. At 640×480 it crops aggressively.

**Fix — `app.py` on Pi:**
- Set capture resolution to `1280×720` (full sensor readout)
- Set `ScalerCrop` to `(0, 0, full_sensor_width, full_sensor_height)` to force full FOV
- Still encode/stream JPEG at 640×480 for bandwidth — but the wider capture means no zoom

**Files changed:** `app.py` (Pi only)

---

## 2. Speed / Low FPS

**Root cause:** Three compounding issues:
1. COCO-SSD MobileNetV2 in TF.js is slow — runs synchronously on every frame
2. `detectLoop` fires `requestAnimationFrame` and awaits `analyze()` — the next frame starts before the current inference finishes, queuing up async calls
3. No frame skipping — inference runs on every single frame

**Fix — `js/app.js`:**
- Add a `_inferring` lock flag — skip inference on a frame if the previous one hasn't finished
- Add skip-frame counter — run YOLO every **2nd frame**, reuse tracked detections on skipped frames
- Feed a **320×320 offscreen canvas** to the model instead of the full video element (model input resolution, not display)

**Fix — `js/neurolens-analyzer.js`:**
- Switch model from COCO-SSD to **YOLOv8n TFJS** (see section 3)
- Expected result: **20–30 FPS** on a modern laptop browser

**Files changed:** `js/app.js`, `js/neurolens-analyzer.js`

---

## 3. Switch from COCO-SSD to YOLOv8n

**Root cause:** COCO-SSD MobileNetV2 has poor recall on partially visible or unusual-angle objects (e.g. a table seen from above, a chair at the side). YOLOv8n is faster and more accurate on the same 80 COCO classes.

**Fix:**
- Load **YOLOv8n** exported to TensorFlow.js format via CDN or local `models/` folder
- Use `@tensorflow/tfjs` for inference — same dependency already loaded
- YOLOv8n uses identical COCO class names → `_navClassMap` needs zero changes
- Model CDN: use the ONNX Runtime Web (`ort-web`) path OR a pre-converted TFJS model hosted on HuggingFace
- Recommended: download `yolov8n_web_model/` (model.json + shards) and serve locally from `models/yolov8n/`
- Input: 640×640 tensor (YOLOv8 native) — but pass 320×320 on Pi for speed
- Output: process raw YOLOv8 output tensor `[1, 84, 8400]` with NMS in JS

**New loader in `neurolens-analyzer.js`:**
```
loadModel() → tf.loadGraphModel('./models/yolov8n/model.json')
detect()    → preprocess frame → run model → decode [1,84,8400] → NMS → return predictions
```

**Files changed:** `js/neurolens-analyzer.js`
**New files:** `models/yolov8n/model.json` + weight shards (downloaded separately)

---

## 4. Closest Object Must Always Be Primary Threat

**Root cause:** Current sort key is `dangerScore` which blends distance (60%) + center position (30%) + object size (10%). A chair perfectly centered at 5m can outscore a table at 1m slightly off-center.

**Fix — `js/neurolens-analyzer.js`:**
- Change primary sort to `estimatedCm` ascending (closest first)
- Keep `dangerScore` as tiebreaker only
- Change distance gate: ignore objects `> 300cm` (already set) — keep this

```js
// Before:
results.sort((a, b) => b.dangerScore - a.dangerScore);

// After:
results.sort((a, b) => {
  if (a.estimatedCm !== b.estimatedCm) return a.estimatedCm - b.estimatedCm;
  return b.dangerScore - a.dangerScore;
});
```

**Files changed:** `js/neurolens-analyzer.js`

---

## 5. Move Left / Move Right Logic — Check Both Sides First

**Root cause:** Current code says "MOVE LEFT" when obstacle is on RIGHT, without checking if LEFT is actually clear. If both sides have obstacles, it still gives a direction which is dangerous.

**Fix — `js/neurolens-analyzer.js`:**

New direction decision function using `closestPerDir` (already computed):

```
Given: obstacle direction, closestPerDir map

if obstacle is CENTER or VERY CLOSE:
  leftClear  = no NEAR/VERY CLOSE obstacle on LEFT
  rightClear = no NEAR/VERY CLOSE obstacle on RIGHT

  if leftClear  AND !rightClear  → "MOVE LEFT"
  if rightClear AND !leftClear   → "MOVE RIGHT"
  if leftClear  AND rightClear   → "MOVE RIGHT" (default preference)
  if !leftClear AND !rightClear  → "STOP — PATH BLOCKED"

if obstacle is LEFT:
  if rightClear → "MOVE RIGHT"
  else          → "STOP — MOVE BACK"

if obstacle is RIGHT:
  if leftClear  → "MOVE LEFT"
  else          → "STOP — MOVE BACK"
```

Additional new alert labels to add:
- `"STOP — PATH BLOCKED"` — all directions obstructed
- `"STOP — MOVE BACK"` — forced to reverse
- `"CAUTION — MOVING OBJECT"` — when `isMoving` is true
- `"LOW OBSTACLE ON FLOOR"` — for `floor hazard` class
- `"STEP DOWN AHEAD"` — for `step down / stairs` class (already exists, ensure it surfaces)
- `"PERSON AHEAD — SLOW DOWN"` — currently persons are INFO-only with no guidance

**Files changed:** `js/neurolens-analyzer.js`

---

## 6. Alert Cooldown — Too Slow and Wrong Key

**Root cause:**
- 3-second cooldown per `class_zone` string → two different chairs share the same cooldown
- No urgency override — NEAR → VERY CLOSE transition silenced for up to 3 seconds
- TTS speech rate too slow for real-time navigation

**Fix — `js/neurolens-analyzer.js`:**
- Cooldown key → `objectId` (tracked object ID), not `class_zone`
- Reduce cooldown to **1.5 seconds**
- Add zone-escalation override: if an object's zone changes from NEAR → VERY CLOSE, fire TTS immediately ignoring cooldown
- Store previous zone per tracked ID to detect escalation

**Fix — `js/app.js`:**
- TTS speech rate: increase from `1.2` to `1.5`
- TTS pitch: keep VERY CLOSE at `1.5`, NEAR at `1.0`
- Cancel any pending speech before speaking new urgent alert

**Files changed:** `js/neurolens-analyzer.js`, `js/app.js`

---

## 7. Additional Guidance Instructions

New alert strings to add (covering gaps in current system):

| Situation | New Alert Label |
|---|---|
| Both sides blocked | `STOP — PATH BLOCKED` |
| Forced to reverse | `STOP — MOVE BACK` |
| Moving object approaching | `CAUTION — MOVING OBJECT` |
| Floor hazard class | `LOW OBSTACLE — WATCH STEP` |
| Stairs detected | `STEP DOWN AHEAD — SLOW` |
| Person in path | `PERSON AHEAD — SLOW DOWN` |
| All clear after obstacle | `PATH CLEAR — PROCEED` (already exists, ensure TTS fires on clear) |

**Files changed:** `js/neurolens-analyzer.js`

---

## File Change Summary

| File | What Changes | Priority |
|---|---|---|
| `app.py` (Pi) | Camera FOV fix — ScalerCrop full sensor | High |
| `js/neurolens-analyzer.js` | YOLOv8n loader + decoder, closest-first sort, direction logic, cooldown fix, new alert labels | High |
| `js/app.js` | Inference lock, skip-frame, 320×320 input canvas, TTS rate | High |
| `models/yolov8n/` | Downloaded YOLOv8n TFJS model (not code — manual step) | High |
| `index.html` | Update model label in footer from COCO-SSD to YOLOv8n | Low |

---

## Implementation Order

1. **Fix Pi camera FOV** in `app.py` — quick win, independent of everything else
2. **Download YOLOv8n TFJS model** into `models/yolov8n/` — needed before step 3
3. **Rewrite `loadModel()` and `detect()`** in `neurolens-analyzer.js` for YOLOv8n
4. **Fix sort order** (closest-first) — 3 lines of change
5. **Fix direction logic** with side-check — ~40 lines
6. **Fix cooldown** — key change + escalation override
7. **Add new alert labels**
8. **Add inference lock + skip-frame + 320×320 input** in `app.js`
9. **Update footer label** in `index.html`

---

## YOLOv8n Model Download (Manual Step)

Run this on your laptop before giving code to Cursor:

```bash
pip install ultralytics
python -c "
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
model.export(format='tfjs', imgsz=640)
"
```

This creates a `yolov8n_web_model/` folder. Copy its contents into:
```
Obstacle detection/models/yolov8n/
```

The `model.json` path in the code will be `./models/yolov8n/model.json`.
