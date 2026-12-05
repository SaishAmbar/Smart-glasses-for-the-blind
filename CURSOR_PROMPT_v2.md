# Cursor / Antigravity Prompt — NeuroLens Obstacle Detection v2

You are improving an existing browser-based obstacle detection system for blind glasses. The project folder is `Obstacle detection/`. Read ALL existing files before making any changes. Here is exactly what to fix and how.

---

## Context — What exists

- `js/neurolens-analyzer.js` — core detection class using COCO-SSD via TF.js
- `js/app.js` — main loop, camera switching, UI updates, ultrasonic WebSocket client
- `index.html` + `index.css` — single-page UI, obstacle detection only
- `models/yolov4-tiny.*` — old Python-side model files, ignore these
- `models/yolov8n/model.json` — YOLOv8n TFJS model (assume this exists after manual export)
- `pi_sensor_server.py` — Pi ultrasonic WebSocket server, DO NOT touch
- `app.py` — Pi camera MJPEG server, modify only the camera config section

---

## Change 1 — `app.py` (Raspberry Pi camera server)

Find where `Picamera2` is configured. Replace the camera configuration to use full sensor FOV:

```python
picam2 = Picamera2()

# Full sensor readout at 1280x720, then downscale stream to 640x480
# This prevents the zoomed-in center-crop behaviour
config = picam2.create_video_configuration(
    main={"size": (640, 480), "format": "RGB888"},
    raw={"size": picam2.sensor_resolution}  # full sensor readout
)

# Force full FOV — no center crop
picam2.configure(config)

# Set ScalerCrop to full sensor area
full_res = picam2.camera_properties['PixelArraySize']
picam2.set_controls({"ScalerCrop": (0, 0, full_res[0], full_res[1])})

picam2.start()
```

If `Picamera2` is already configured differently, replace only the configuration block. Do not touch the Flask routes or MJPEG streaming logic.

---

## Change 2 — `js/neurolens-analyzer.js` — Switch to YOLOv8n

### 2a. Replace `loadModel()`

Remove the COCO-SSD CDN script loader entirely. Replace with:

```javascript
async loadModel() {
  if (this._loaded || this._loading) return;
  this._loading = true;

  try {
    if (!window.tf) {
      await this._loadScript('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.17.0/dist/tf.min.js');
    }
    // Load YOLOv8n exported as TFJS graph model
    this._model = await window.tf.loadGraphModel('./models/yolov8n/model.json');
    this._loaded = true;
    this._loading = false;
    console.log('[NeuroLens] YOLOv8n model loaded');
  } catch (err) {
    this._loading = false;
    console.error('[NeuroLens] Failed to load YOLOv8n:', err);
    throw err;
  }
}
```

### 2b. Replace the raw `detect()` call inside `analyze()`

Remove:
```javascript
predictions = await this._model.detect(video);
```

Replace with this full YOLOv8n inference block:

```javascript
// Preprocess: draw video to 640x640 offscreen canvas, convert to tensor
const inputSize = 640;
if (!this._inferCanvas) {
  this._inferCanvas = document.createElement('canvas');
  this._inferCanvas.width = inputSize;
  this._inferCanvas.height = inputSize;
  this._inferCtx = this._inferCanvas.getContext('2d');
}
this._inferCtx.drawImage(video, 0, 0, inputSize, inputSize);

const inputTensor = window.tf.tidy(() => {
  return window.tf.browser.fromPixels(this._inferCanvas)
    .toFloat()
    .div(255.0)
    .expandDims(0); // [1, 640, 640, 3]
});

// Run inference — YOLOv8n output shape: [1, 84, 8400]
const outputTensor = await this._model.executeAsync(inputTensor);
inputTensor.dispose();

// Decode output
const rawData = await outputTensor.data();
outputTensor.dispose();

// rawData is flat [1 * 84 * 8400] — reshape mentally as [84][8400]
// First 4 rows = cx, cy, w, h (normalized 0-1 relative to 640x640)
// Rows 4-83 = class scores (80 classes)
const numBoxes = 8400;
const numAttrs = 84;

const scaleX = canvasWidth / inputSize;
const scaleY = canvasHeight / inputSize;

const rawPredictions = [];
for (let i = 0; i < numBoxes; i++) {
  // Find best class
  let bestScore = 0;
  let bestClass = -1;
  for (let c = 0; c < 80; c++) {
    const score = rawData[(4 + c) * numBoxes + i];
    if (score > bestScore) {
      bestScore = score;
      bestClass = c;
    }
  }

  if (bestScore < 0.25) continue; // confidence threshold

  const cx = rawData[0 * numBoxes + i];
  const cy = rawData[1 * numBoxes + i];
  const w  = rawData[2 * numBoxes + i];
  const h  = rawData[3 * numBoxes + i];

  // Convert from cx/cy/w/h normalized to x/y/w/h pixel coords on canvas
  const x = (cx - w / 2) * scaleX * inputSize;
  const y = (cy - h / 2) * scaleY * inputSize;
  const bw = w * scaleX * inputSize;
  const bh = h * scaleY * inputSize;

  rawPredictions.push({
    class: this._cocoClasses[bestClass] || 'unknown',
    score: bestScore,
    bbox: [x, y, bw, bh]
  });
}

// Apply NMS per class
predictions = this._applyNMS(rawPredictions, 0.45);
```

### 2c. Add `_cocoClasses` array and `_applyNMS()` method

Add this array as a class property in the constructor:

```javascript
this._cocoClasses = [
  'person','bicycle','car','motorcycle','airplane','bus','train','truck','boat',
  'traffic light','fire hydrant','stop sign','parking meter','bench','bird','cat',
  'dog','horse','sheep','cow','elephant','bear','zebra','giraffe','backpack',
  'umbrella','handbag','tie','suitcase','frisbee','skis','snowboard','sports ball',
  'kite','baseball bat','baseball glove','skateboard','surfboard','tennis racket',
  'bottle','wine glass','cup','fork','knife','spoon','bowl','banana','apple',
  'sandwich','orange','broccoli','carrot','hot dog','pizza','donut','cake','chair',
  'couch','potted plant','bed','dining table','toilet','tv','laptop','mouse',
  'remote','keyboard','cell phone','microwave','oven','toaster','sink',
  'refrigerator','book','clock','vase','scissors','teddy bear','hair drier',
  'toothbrush'
];
```

Add this method to the class:

```javascript
_applyNMS(predictions, iouThreshold) {
  // Group by class
  const byClass = {};
  for (const p of predictions) {
    if (!byClass[p.class]) byClass[p.class] = [];
    byClass[p.class].push(p);
  }

  const result = [];
  for (const cls in byClass) {
    const preds = byClass[cls].sort((a, b) => b.score - a.score);
    const kept = [];
    const suppressed = new Set();

    for (let i = 0; i < preds.length; i++) {
      if (suppressed.has(i)) continue;
      kept.push(preds[i]);
      for (let j = i + 1; j < preds.length; j++) {
        if (this._iou(preds[i].bbox, preds[j].bbox) > iouThreshold) {
          suppressed.add(j);
        }
      }
    }
    result.push(...kept);
  }
  return result;
}

_iou(a, b) {
  const [ax, ay, aw, ah] = a;
  const [bx, by, bw, bh] = b;
  const ix = Math.max(ax, bx);
  const iy = Math.max(ay, by);
  const iw = Math.min(ax + aw, bx + bw) - ix;
  const ih = Math.min(ay + ah, by + bh) - iy;
  if (iw <= 0 || ih <= 0) return 0;
  const inter = iw * ih;
  return inter / (aw * ah + bw * bh - inter);
}
```

---

## Change 3 — `js/neurolens-analyzer.js` — Fix closest-object sorting

Find this line:
```javascript
results.sort((a, b) => b.dangerScore - a.dangerScore);
```

Replace with:
```javascript
// Primary sort: closest object first. Secondary: danger score.
results.sort((a, b) => {
  if (Math.abs(a.estimatedCm - b.estimatedCm) > 20) return a.estimatedCm - b.estimatedCm;
  return b.dangerScore - a.dangerScore;
});
```

---

## Change 4 — `js/neurolens-analyzer.js` — Fix direction logic

Find and replace the entire alert label building block (the section that sets `alertLabel` based on `mostDangerous.direction`). Replace the full `if/else` chain with this new function and call:

Add this method to the class:

```javascript
_buildAlertLabel(mostDangerous, closestPerDir, canvasWidth) {
  if (!mostDangerous) return 'SAFE PATH';

  const obj = mostDangerous;

  // Special cases first
  if (obj.class === 'wall') return 'DANGER: WALL AHEAD — STOP';
  if (obj.class === 'step down / stairs') return 'STEP DOWN AHEAD — SLOW';
  if (obj.class === 'floor hazard') return 'LOW OBSTACLE — WATCH STEP';
  if (obj.isPerson) return 'PERSON AHEAD — SLOW DOWN';
  if (obj.isMoving) return 'CAUTION — MOVING OBJECT';

  // Determine which sides are blocked (NEAR or VERY CLOSE counts as blocked)
  const blockedZones = new Set(['NEAR', 'VERY CLOSE']);
  const leftBlocked  = closestPerDir['LEFT']   && blockedZones.has(closestPerDir['LEFT'].zone);
  const rightBlocked = closestPerDir['RIGHT']  && blockedZones.has(closestPerDir['RIGHT'].zone);

  if (obj.zone === 'VERY CLOSE' && obj.estimatedCm < 50) {
    // Extremely close — urgent stop variant
    if (!leftBlocked && rightBlocked)  return 'MOVE LEFT — STOP';
    if (!rightBlocked && leftBlocked)  return 'MOVE RIGHT — STOP';
    if (!leftBlocked && !rightBlocked) return 'MOVE RIGHT — STOP';
    return 'STOP — PATH BLOCKED';
  }

  if (obj.direction === 'CENTER') {
    if (!leftBlocked && rightBlocked)  return 'MOVE LEFT';
    if (!rightBlocked && leftBlocked)  return 'MOVE RIGHT';
    if (!leftBlocked && !rightBlocked) return 'MOVE RIGHT';
    return 'STOP — PATH BLOCKED';
  }

  if (obj.direction === 'LEFT') {
    if (!rightBlocked) return 'MOVE RIGHT';
    return 'STOP — MOVE BACK';
  }

  if (obj.direction === 'RIGHT') {
    if (!leftBlocked) return 'MOVE LEFT';
    return 'STOP — MOVE BACK';
  }

  return 'OBSTACLE AHEAD';
}
```

Then in the `analyze()` method, replace the alertLabel assignment with:

```javascript
// Build closestPerDir map (already used by _drawDirectionIndicators)
const closestPerDir = { LEFT: null, CENTER: null, RIGHT: null };
for (const r of results) {
  if (!closestPerDir[r.direction] || r.estimatedCm < closestPerDir[r.direction].estimatedCm) {
    closestPerDir[r.direction] = r;
  }
}

alertLabel = this._buildAlertLabel(mostDangerous, closestPerDir, canvasWidth);
```

Also update `_getWarningTextAndIcon()` to call `_buildAlertLabel()` for consistency — replace its internal if/else with a call to `this._buildAlertLabel(mostDangerous, {LEFT: null, CENTER: null, RIGHT: null}, frameWidth)`. Pass `{}` as closestPerDir since warning panel doesn't have it — it's acceptable there.

---

## Change 5 — `js/neurolens-analyzer.js` — Fix alert cooldown

### 5a. Change cooldown key from class+zone to object ID

Find:
```javascript
const cooldownKey = `${mostDangerous.class}_${alertZone}`;
```
Replace with:
```javascript
const cooldownKey = `obj_${mostDangerous.id}`;
```

### 5b. Reduce cooldown from 3000ms to 1500ms

Find:
```javascript
if (now - lastAlertTime < 3000) {
```
Replace with:
```javascript
if (now - lastAlertTime < 1500) {
```

### 5c. Add zone-escalation override

Add a `_prevZones` map in the constructor:
```javascript
this._prevZones = {}; // objectId → last zone
```

Before the cooldown check, add:
```javascript
// Escalation override: if zone worsened, fire immediately
const prevZone = this._prevZones[mostDangerous.id];
const zoneRank = { 'SAFE': 0, 'INFO': 0, 'NEAR': 1, 'VERY CLOSE': 2 };
const escalated = prevZone && zoneRank[alertZone] > zoneRank[prevZone];
this._prevZones[mostDangerous.id] = alertZone;

if (escalated) {
  // Force fire — skip cooldown
  this._alertCooldowns[cooldownKey] = now;
  cooldownActive = false;
}
```

---

## Change 6 — `js/app.js` — Inference lock + TTS fixes

### 6a. Add inference lock to prevent async queue buildup

In the `detectLoop` function, add a lock:

At the top of the file (near other `let` declarations), add:
```javascript
let _inferring = false;
let _skipFrame = 0;
```

Inside `detectLoop`, replace:
```javascript
if (neurolensAnalyzer.isLoaded) {
  const obstacleMode = ...
  neurolensAnalyzer.analyze(...).then(result => { updateUI(result); });
}
```

With:
```javascript
if (neurolensAnalyzer.isLoaded && !_inferring) {
  _skipFrame = (_skipFrame + 1) % 2;
  if (_skipFrame === 0) { // run inference every 2nd frame
    _inferring = true;
    const obstacleMode = DOM.nlModeSelect ? DOM.nlModeSelect.value : 'navigation';
    neurolensAnalyzer.analyze(
      DOM.webcam, ctx, DOM.canvas.width, DOM.canvas.height,
      false, obstacleMode, { ultrasonicCm: ultrasonic.distanceCm }
    ).then(result => {
      updateUI(result);
      _inferring = false;
    }).catch(() => { _inferring = false; });
  }
}
```

### 6b. Fix TTS in `updateUI()`

Find the audio block:
```javascript
const msg = new SpeechSynthesisUtterance(result.alertLabel);
msg.rate = 1.2;
```

Replace with:
```javascript
window.speechSynthesis.cancel(); // clear queue before speaking
const msg = new SpeechSynthesisUtterance(result.alertLabel);
msg.rate = 1.5; // faster for real-time navigation
msg.pitch = result.alertZone === 'VERY CLOSE' ? 1.5 : 1.0;
msg.volume = 1.0;
```

---

## Change 7 — `index.html` — Update model label

Find any text that says `COCO-SSD` in the footer or stats area and replace with `YOLOv8n`.

In `js/neurolens-analyzer.js`, find:
```javascript
ctx.fillText('MODEL: COCO-SSD | Navigation Mode', 18, y + 16);
```
Replace with:
```javascript
ctx.fillText('MODEL: YOLOv8n | Navigation Mode', 18, y + 16);
```

---

## Do NOT change

- `pi_sensor_server.py` — leave completely untouched
- `index.css` — no style changes needed
- `_navClassMap`, `_knownHeights`, `_zoneColors` — keep all existing values
- The tracking system (`_trackedObjects`, centroid matching, `_holdFrames`, `_confirmFrames`) — keep unchanged
- The wall detection heuristic (`_detectWall`) — keep unchanged
- The ultrasonic fusion logic (`_fuseUltrasonicDistance`) — keep unchanged
- `UltrasonicClient` class in `app.js` — keep unchanged
- Pi camera switch logic in `app.js` — keep unchanged

---

## Important notes

1. **YOLOv8n model must already exist** at `models/yolov8n/model.json` before the JS changes will work. Do not write code to download it — it is placed there manually.

2. **Test order:** After changes, open browser console and check:
   - `[NeuroLens] YOLOv8n model loaded` — model loaded correctly
   - No tensor shape errors — if you see `[1, 84, 8400]` shape errors, the model is outputting transposed — swap `numAttrs` and `numBoxes` in the decode loop
   - FPS counter should show 20+ FPS

3. **Fallback:** If YOLOv8n model file is missing at runtime, add a console error and do not crash — `loadModel()` should throw a readable error message.

4. **The `analyze()` method signature stays the same** — `app.js` calls it identically, only internal inference changes.
