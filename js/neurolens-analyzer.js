/**
 * NeuroLens — Browser-Based Obstacle Detection Analyzer
 * Uses TensorFlow.js YOLOv8n for real-time object detection with
 * distance estimation and threat classification.
 */

export class NeuroLensAnalyzer {
  constructor() {
    this._model = null;
    this._loading = false;
    this._loaded = false;
    this._startTime = Date.now();
    this._frameCount = 0;

    // ── Camera intrinsics ──
    // Focal length in pixels is a property of the lens AND the frame size:
    // the same object at the same distance covers half as many pixels at
    // 640x480 as it does at 1280x720. It must therefore be derived from the
    // live resolution, never hardcoded. _updateIntrinsics() recomputes it
    // whenever the frame width changes.
    this._hfovDeg = 78;         // horizontal field of view of the active camera
    this._fovRefAspect = 16 / 9; // aspect ratio at which that HFOV is specified
    this._focalScale = 1.0;     // manual trim if distances read consistently high/low
    this._focalLength = 790;    // px — placeholder for 720p @ 78°, recomputed per frame
    this._intrinsicsHeight = 0;

    // Known real-world heights in cm
    this._knownHeights = {
      person: 170,
      wall: 200,
      // Furniture
      chair: 90,
      couch: 85,
      sofa: 85,
      bench: 50,
      'dining table': 75,
      bed: 60,
      toilet: 45,
      'potted plant': 60,
      // Bags / luggage
      backpack: 50,
      handbag: 35,
      suitcase: 65,
      // Appliances / electronics
      refrigerator: 180,
      'cupboard/closet': 180,
      tv: 80,
      laptop: 25,
      'cell phone': 15,
      keyboard: 5,
      monitor: 50,
      microwave: 35,
      oven: 90,
      'washing machine': 90,
      // Food / small items (floor tripping hazards)
      bottle: 30,
      cup: 12,
      bowl: 10,
      vase: 35,
      // Tools / hazards
      scissors: 20,
      knife: 25,
      // Heuristic categories
      'large obstacle': 180,
      'pole/pillar': 210,
      'step down / stairs': 20,
      'floor hazard': 15,
      'low obstacle': 35,
      // Desktop items
      pen: 15,
      spectacles: 5,
      headset: 18,
      mouse: 5,
      remote: 15,
      book: 22,
      toothbrush: 18,
      'hair drier': 22,
      'wine glass': 10,
    };

    // Whitelist: COCO class → display label
    // 'person' is detected but treated as INFO-only (no danger alerts)
    // Labels now preserve the actual object name for spoken feedback
    this._navClassMap = {
      'person':        'person',
      'wall':          'wall',
      // Furniture
      'chair':         'chair',
      'couch':         'couch',
      'sofa':          'sofa',
      'dining table':  'table',
      'bench':         'bench',
      'bed':           'bed',
      'toilet':        'toilet',
      'potted plant':  'potted plant',
      // Bags / luggage (tripping hazards)
      'backpack':      'backpack',
      'handbag':       'handbag',
      'suitcase':      'suitcase',
      // Appliances & electronics
      'refrigerator':  'refrigerator',
      'tv':            'TV',
      'laptop':        'laptop',
      'keyboard':      'keyboard',
      'microwave':     'microwave',
      'oven':          'oven',
      // Small items
      'bottle':        'bottle',
      'cup':           'cup',
      'bowl':          'bowl',
      'vase':          'vase',
      'scissors':      'scissors',
      'knife':         'knife',
      // Clocks often misclassified as fans
      'clock':         'fan/clock',
    };

    // Whitelist: COCO class → display label for Desktop mode
    this._desktopClassMap = {
      'toothbrush':    'pen',
      'scissors':      'scissors/spectacles',
      'knife':         'pen',
      'wine glass':    'glass/cup',
      'cup':           'cup/headset',
      'teddy bear':    'headset/toy',
      'mouse':         'mouse',
      'keyboard':      'keyboard',
      'cell phone':    'cell phone',
      'remote':        'remote',
      'book':          'book',
      'bottle':        'bottle',
      'bowl':          'bowl/spectacles',
      'laptop':        'laptop',
      'vase':          'vase',
      'clock':         'clock',
      'pen':           'pen',
      'spectacles':    'spectacles',
      'headset':       'headset',
      'wall':          'wall',
    };

    // Blacklist: COCO classes that should NEVER be detected or spoken
    // (vehicles, animals, food, sports gear — irrelevant for indoor/pedestrian use)
    this._blacklistedClasses = new Set([
      'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
      'traffic light', 'fire hydrant', 'stop sign', 'parking meter',
      'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe',
      'umbrella', 'tie', 'frisbee', 'skis', 'snowboard', 'sports ball',
      'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
      'fork', 'spoon', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
      'hot dog', 'pizza', 'donut', 'cake', 'toaster', 'sink', 'hair drier',
    ]);

    // Tracking state for anti-flicker & stabilization
    this._trackedObjects = [];
    this._nextTrackId = 1;
    this._holdFrames = 15; // Hold lost objects for ~500ms (15 frames)
    this._confirmFrames = 3; // Confirm objects after 3 frames of consecutive detections

    // Alert cooldown state
    this._alertCooldowns = {};
    this._prevZones = {}; // objectId → last zone

    // Wall detection state — a featureless surface must persist across
    // several frames before it is reported, so that motion blur, a passing
    // shadow or one dim frame cannot raise an alert.
    this._wallStreak = 0;
    this._WALL_CONFIRM_FRAMES = 5;

    // COCO 80 class names (YOLOv8n output order)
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

    // Zone thresholds in cm (synced with Python config)
    this._VERY_CLOSE_CM = 100;      // < 1.0m
    this._NEAR_CM = 200;            // 1.0m – 2.0m
    this._MAX_DISTANCE_CM = 500;    // Ignore > 5m (raised from 3m so persons are not dropped)

    this._VERY_CLOSE_RATIO = 0.60;  // bbox > 60% frame height
    this._NEAR_RATIO = 0.30;        // bbox 30-60%

    // Zone colors for canvas rendering
    this._zoneColors = {
      'SAFE':       { main: '#00ff80', glow: 'rgba(0, 255, 128, 0.08)' },
      'NEAR':       { main: '#ffc800', glow: 'rgba(255, 200, 0, 0.08)' },
      'VERY CLOSE': { main: '#ff4040', glow: 'rgba(255, 64, 64, 0.12)' },
      'INFO':       { main: '#60a0ff', glow: 'rgba(96, 160, 255, 0.06)' },
    };
  }

  /** Load the YOLOv8n TFJS model */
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

  /** Load an external script dynamically */
  _loadScript(src) {
    return new Promise((resolve, reject) => {
      if (document.querySelector(`script[src="${src}"]`)) {
        resolve();
        return;
      }
      const script = document.createElement('script');
      script.src = src;
      script.onload = resolve;
      script.onerror = reject;
      document.head.appendChild(script);
    });
  }

  get isLoaded() { return this._loaded; }

  /**
   * Declare the horizontal field of view of the camera currently feeding
   * analyze(). Call this when switching cameras — a Pi camera module and a
   * laptop webcam have very different FOVs, and using the wrong one scales
   * every distance estimate by a constant factor.
   * @param {number} deg horizontal FOV in degrees
   * @param {number} [refAspect] aspect ratio the HFOV figure is quoted at (default 16:9)
   */
  setCameraFov(deg, refAspect) {
    if (typeof deg !== 'number' || !(deg > 10 && deg < 180)) return;
    this._hfovDeg = deg;
    if (typeof refAspect === 'number' && refAspect > 0) this._fovRefAspect = refAspect;
    this._intrinsicsHeight = 0; // force recompute on next frame
  }

  /**
   * Derive focal length in pixels from the live frame height.
   *
   * Ranging divides by bounding-box *height*, so the focal length is tied to
   * the vertical axis: that stays correct both under a pure downscale and
   * under an aspect change where the camera crops horizontally and preserves
   * vertical FOV. Deriving it from width instead is off by the aspect ratio
   * in the second case.
   */
  _updateIntrinsics(frameHeight) {
    if (!frameHeight || frameHeight === this._intrinsicsHeight) return;
    const halfHfov = (this._hfovDeg * Math.PI / 180) / 2;
    const halfVfov = Math.atan(Math.tan(halfHfov) / this._fovRefAspect);
    this._focalLength = ((frameHeight / 2) / Math.tan(halfVfov)) * this._focalScale;
    this._intrinsicsHeight = frameHeight;
    console.log(`[NeuroLens] intrinsics: ${frameHeight}px tall @ ${this._hfovDeg}° HFOV → focal ${this._focalLength.toFixed(0)}px`);
  }

  /**
   * Analyze a video frame for obstacles.
   * @param {HTMLVideoElement} video
   * @param {CanvasRenderingContext2D} ctx - overlay canvas context
   * @param {number} canvasWidth
   * @param {number} canvasHeight
   * @returns {Object} analysis result
   */
  async analyze(video, ctx, canvasWidth, canvasHeight, isMirrored = false, mode = 'navigation', options = {}) {
    if (!this._loaded || !this._model) {
      return this._emptyResult();
    }

    this._frameCount++;
    this._updateIntrinsics(canvasHeight);

    // Run YOLOv8n inference with error handling
    let predictions;
    try {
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

        if (bestScore < 0.20) continue; // confidence threshold (lowered to 0.20 to catch persons)

        const cx = rawData[0 * numBoxes + i];
        const cy = rawData[1 * numBoxes + i];
        const w  = rawData[2 * numBoxes + i];
        const h  = rawData[3 * numBoxes + i];

        // Convert from cx/cy/w/h to x/y/w/h pixel coords on canvas
        const bx = (cx - w / 2) * scaleX;
        const by = (cy - h / 2) * scaleY;
        const bw = w * scaleX;
        const bh = h * scaleY;

        rawPredictions.push({
          class: this._cocoClasses[bestClass] || 'unknown',
          score: bestScore,
          bbox: [bx, by, bw, bh]
        });
      }

      // Apply NMS per class
      predictions = this._applyNMS(rawPredictions, 0.45);
    } catch (err) {
      console.error('[NeuroLens] Detection error:', err);
      return this._emptyResult();
    }

    // Throttled logging for debugging
    if (this._frameCount % 30 === 0) {
      console.log("[NeuroLens] Raw predictions:", predictions);
    }

    // Filter to whitelisted classes and apply heuristics
    const tempPredictions = [];
    for (const p of predictions) {
      const [x, y, w, h] = p.bbox;
      const areaRatio = (w * h) / (canvasWidth * canvasHeight);

      // Dynamic confidence threshold: lower the score limit to 0.12 if the object covers
      // a significant portion of the screen (>= 12% area), which indicates a close/cropped threat.
      const minScore = areaRatio >= 0.12 ? 0.12 : 0.25;
      if (p.score < minScore) continue;

      // Skip blacklisted classes (vehicles, animals, food, etc.)
      if (this._blacklistedClasses.has(p.class)) continue;

      const cX = x + w / 2;
      const cY = y + h / 2;

      // Check whitelist
      const activeMap = mode === 'desktop' ? this._desktopClassMap : this._navClassMap;
      let mappedClass = activeMap[p.class];

      // Desktop Heuristic: remote with aspect ratio < 2.0 is likely a mouse
      if (mode === 'desktop' && p.class === 'remote') {
        const aspect = w > h ? w / h : h / w;
        if (aspect < 2.0) {
          mappedClass = 'mouse';
        }
      }

      // Heuristic 1: Large nearby unlabelled blob → use COCO name or 'object' (only in navigation mode)
      if (!mappedClass && mode === 'navigation') {
        const isLargeObstacle = areaRatio > 0.10;
        if (isLargeObstacle) {
          mappedClass = p.class || 'object';
        }
      }

      // Heuristic 2: Tall and thin → 'pole/pillar' (only in navigation mode)
      if (!mappedClass && mode === 'navigation') {
        const isPillar = (h / canvasHeight > 0.40) && (w / canvasWidth < 0.12) && (h / w > 3.0);
        if (isPillar) {
          mappedClass = 'pole/pillar';
        }
      }

      // Heuristic 3: Wide flat band near bottom of frame → 'step down / stairs' (only in navigation mode)
      if (!mappedClass && mode === 'navigation') {
        const isStep = (cY / canvasHeight > 0.65) && (h / canvasHeight < 0.22) && (w / canvasWidth > 0.30);
        if (isStep) {
          mappedClass = 'step down / stairs';
        }
      }

      // Heuristic 4: Small low item at bottom of frame → use COCO name or 'object' (only in navigation mode)
      if (!mappedClass && mode === 'navigation') {
        const isFloorHazard = (cY / canvasHeight > 0.75) && (areaRatio < 0.04) && p.score > 0.30;
        if (isFloorHazard) {
          mappedClass = p.class || 'object';
        }
      }

      if (mappedClass) {
        tempPredictions.push({
          class: mappedClass,
          score: p.score,
          bbox: p.bbox,
          isReclassifiedFan: mappedClass === 'fan/clock' && p.class === 'person'
        });
      }
    }

    // Filter out duplicate clock detections that overlap with a larger reclassified pedestal fan
    const predictionsWithHeuristics = [];
    const reclassifiedFans = tempPredictions.filter(tp => tp.isReclassifiedFan);

    for (const tp of tempPredictions) {
      if (tp.class === 'fan/clock' && !tp.isReclassifiedFan) {
        const [qx, qy, qw, qh] = tp.bbox;
        let isDuplicate = false;
        for (const fan of reclassifiedFans) {
          const [fx, fy, fw, fh] = fan.bbox;
          if (fw > qw * 1.2 && fh > qh * 1.5) {
            const horizInside = qx >= fx - 15 && (qx + qw) <= (fx + fw + 15);
            const vertInside = qy >= fy - 15 && (qy + qh) <= (fy + fh + 15);
            if (horizInside && vertInside) {
              isDuplicate = true;
              break;
            }
          }
        }
        if (isDuplicate) continue;
      }
      predictionsWithHeuristics.push(tp);
    }

    // Centroid-based matching and tracking for anti-flicker stabilization & motion detection
    for (const pred of predictionsWithHeuristics) {
      const [x, y, w, h] = pred.bbox;
      const cX = x + w / 2;
      const cY = y + h / 2;

      let bestMatch = null;
      let minDistance = 80; // association threshold in pixels

      for (const tObj of this._trackedObjects) {
        const dx = tObj.centerX - cX;
        const dy = tObj.centerY - cY;
        const dist = Math.sqrt(dx * dx + dy * dy);
        if (dist < minDistance) {
          minDistance = dist;
          bestMatch = tObj;
        }
      }

      if (bestMatch) {
        // Update matched object
        const dx = cX - bestMatch.centerX;
        const dy = cY - bestMatch.centerY;
        const velocity = Math.sqrt(dx * dx + dy * dy);

        bestMatch.bbox = pred.bbox;
        bestMatch.centerX = cX;
        bestMatch.centerY = cY;
        bestMatch.class = pred.class;
        bestMatch.confidence = pred.score;
        bestMatch.framesDetected++;
        bestMatch.framesLost = 0;
        bestMatch.velocity = velocity;
        bestMatch.isMoving = velocity > 12; // flagged as moving if centroid shifts fast
        bestMatch.matched = true;
      } else {
        // New tracked object candidate
        this._trackedObjects.push({
          id: this._nextTrackId++,
          class: pred.class,
          confidence: pred.score,
          bbox: pred.bbox,
          centerX: cX,
          centerY: cY,
          framesDetected: 1,
          framesLost: 0,
          velocity: 0,
          isMoving: false,
          isConfirmed: false,
          matched: true
        });
      }
    }

    // Stale/Hold confirmation update
    // Desktop mode: confirm immediately (1 frame) so small objects are shown right away
    // Navigation mode: require 3 frames to suppress flicker
    const effectiveConfirmFrames = mode === 'desktop' ? 1 : this._confirmFrames;
    for (const tObj of this._trackedObjects) {
      if (!tObj.matched) {
        tObj.framesLost++;
      } else {
        tObj.matched = false; // Reset matching flag for next frame
      }

      if (tObj.framesDetected >= effectiveConfirmFrames) {
        tObj.isConfirmed = true;
      }
    }

    // Keep confirmed or held objects, filter out stale ones
    this._trackedObjects = this._trackedObjects.filter(tObj => tObj.framesLost < this._holdFrames);

    // Apply distance gate and threat level classification
    const results = [];
    let activeDetections = this._trackedObjects.filter(tObj => tObj.isConfirmed);
    activeDetections = this._fuseUltrasonicDistance(activeDetections, canvasWidth, options.ultrasonicCm);

    const maxDistanceCm = mode === 'desktop' ? 150 : this._MAX_DISTANCE_CM;

    for (const obj of activeDetections) {
      const [x, y, w, h] = obj.bbox;
      const estimatedCm = this._estimateDistance(obj.class, h, canvasHeight);

      // Distance gate: ignore objects > maxDistanceCm away
      if (estimatedCm > maxDistanceCm) continue;

      const zone = this._classifyZoneDynamic(
        estimatedCm, obj.bbox, canvasHeight, mode, this._hasKnownHeight(obj.class)
      );
      const rawDirection = this._classifyDirection(obj.centerX, canvasWidth);
      const direction = isMirrored ? (rawDirection === 'LEFT' ? 'RIGHT' : (rawDirection === 'RIGHT' ? 'LEFT' : 'CENTER')) : rawDirection;
      const dangerScore = this._calculateDangerDynamic(estimatedCm, obj.centerX, canvasWidth, obj.class, mode);

      results.push({
        id: obj.id,
        class: obj.class,
        confidence: obj.confidence,
        bbox: obj.bbox,
        centerX: obj.centerX,
        centerY: obj.centerY,
        estimatedCm,
        zone,
        direction,
        dangerScore,
        isPerson: false,
        isMoving: obj.isMoving
      });
    }

    // Check for a flat, featureless surface ahead (only in navigation mode).
    // Vision cannot range a textureless wall, so this is reported
    // conservatively: it never overrides a measured detection, and it only
    // escalates to VERY CLOSE when the ultrasonic sensor supplies a real
    // distance to back it up.
    const isWallAhead = mode === 'navigation' && this._detectWall(video, canvasWidth, canvasHeight);
    if (isWallAhead) {
      const centreAlreadyBlocked = results.some(
        r => r.direction === 'CENTER' && r.estimatedCm < this._NEAR_CM
      );

      if (!centreAlreadyBlocked) {
        const sonarCm = options.ultrasonicCm;
        const hasSonar = typeof sonarCm === 'number' && sonarCm > 0 && sonarCm <= 380;
        // Without a sensor reading, place the wall at the near/safe boundary so
        // it warns without outranking anything actually measured as closer.
        const wallCm = hasSonar ? sonarCm : this._NEAR_CM - 1;

        results.push({
          id: 9999,
          class: 'wall',
          confidence: hasSonar ? 0.95 : 0.50,
          bbox: [0, 0, canvasWidth, canvasHeight],
          centerX: canvasWidth / 2,
          centerY: canvasHeight / 2,
          estimatedCm: wallCm,
          zone: wallCm < this._VERY_CLOSE_CM ? 'VERY CLOSE' : 'NEAR',
          direction: 'CENTER',
          dangerScore: hasSonar ? 0.90 : 0.50,
          distanceSource: hasSonar ? 'ultrasonic' : 'camera',
          isPerson: false,
          isMoving: false
        });
      }
    }

    // Primary sort: closest object first. Secondary: danger score.
    results.sort((a, b) => {
      if (Math.abs(a.estimatedCm - b.estimatedCm) > 20) return a.estimatedCm - b.estimatedCm;
      return b.dangerScore - a.dangerScore;
    });

    // Draw HUD
    const elapsed = (Date.now() - this._startTime) / 1000;
    this._drawHUD(ctx, canvasWidth, canvasHeight, results, elapsed, isMirrored, mode);

    // Build final context-aware result object
    // Pick the closest / most dangerous result as the primary threat
    const mostDangerous = results[0] || null;
    let alertZone = 'SAFE';
    let alertLabel = 'SAFE PATH';
    let cooldownActive = false;
    // Track the estimated cm for DANGER:STOP threshold
    if (mostDangerous) mostDangerous.estimatedCm = mostDangerous.estimatedCm || 999;

    if (mostDangerous) {
      alertZone = mostDangerous.zone;

      // Map to navigation-assistant / desktop alert labels
      if (mode === 'desktop') {
        if (alertZone === 'VERY CLOSE') {
          alertLabel = `CLOSE: ${mostDangerous.class.toUpperCase()}`;
        } else if (alertZone === 'NEAR') {
          alertLabel = `NEAR: ${mostDangerous.class.toUpperCase()}`;
        } else {
          alertLabel = `DETECTED: ${mostDangerous.class.toUpperCase()}`;
        }
      } else {
        // Build closestPerDir map for context-aware direction guidance
        const closestPerDir = { LEFT: null, CENTER: null, RIGHT: null };
        for (const r of results) {
          if (!closestPerDir[r.direction] || r.estimatedCm < closestPerDir[r.direction].estimatedCm) {
            closestPerDir[r.direction] = r;
          }
        }

        alertLabel = this._buildAlertLabel(mostDangerous, closestPerDir, canvasWidth);
      }

      // Check Warning Cooldown (1.5 seconds, keyed by object ID)
      const now = Date.now();
      const cooldownKey = `obj_${mostDangerous.id}`;
      const lastAlertTime = this._alertCooldowns[cooldownKey] || 0;

      // Escalation override: if zone worsened, fire immediately
      const prevZone = this._prevZones[mostDangerous.id];
      const zoneRank = { 'SAFE': 0, 'INFO': 0, 'NEAR': 1, 'VERY CLOSE': 2 };
      const escalated = prevZone && zoneRank[alertZone] > zoneRank[prevZone];
      this._prevZones[mostDangerous.id] = alertZone;

      if (escalated) {
        // Force fire — skip cooldown
        this._alertCooldowns[cooldownKey] = now;
        cooldownActive = false;
      } else if (now - lastAlertTime < 4000) {
        cooldownActive = true;
      } else {
        this._alertCooldowns[cooldownKey] = now;
      }
    }

    return {
      detectionCount: results.length,
      alertZone,
      alertLabel,
      cooldownActive,
      mostDangerous: mostDangerous ? {
        class: mostDangerous.class,
        zone: mostDangerous.zone,
        direction: mostDangerous.direction,
        distanceM: (mostDangerous.estimatedCm / 100).toFixed(1) + (mostDangerous.distanceSource === 'ultrasonic' ? 'm (sensor)' : 'm (est.)'),
        dangerScore: mostDangerous.dangerScore.toFixed(2),
        isMoving: mostDangerous.isMoving
      } : null,
      detections: results.map(r => ({
        class: r.class,
        zone: r.zone,
        direction: r.direction,
        distanceM: (r.estimatedCm / 100).toFixed(1) + (r.distanceSource === 'ultrasonic' ? 'm (sensor)' : 'm (est.)'),
        confidence: (r.confidence * 100).toFixed(0) + '%',
        isMoving: r.isMoving
      })),
    };
  }

    _fuseUltrasonicDistance(detections, frameWidth, ultrasonicCm) {
    if (ultrasonicCm === null || ultrasonicCm === undefined) return detections;
    if (ultrasonicCm > 380) return detections;
    const leftBound  = frameWidth * 0.30;
    const rightBound = frameWidth * 0.70;
    return detections.map(det => {
      if (det.centerX >= leftBound && det.centerX <= rightBound) {
        return { ...det, estimatedCm: ultrasonicCm, distanceSource: 'ultrasonic' };
      }
      return { ...det, distanceSource: 'camera' };
    });
  }

  // ══════════════════════════════════════════════════════════════════════
  //  DISTANCE ESTIMATION
  // ══════════════════════════════════════════════════════════════════════

  /** True when this class has a real-world height, so pinhole ranging applies. */
  _hasKnownHeight(className) {
    return this._knownHeights[className] > 0;
  }

  _estimateDistance(className, bboxHeight, frameHeight) {
    const knownH = this._knownHeights[className];
    if (knownH && bboxHeight > 0) {
      return (knownH * this._focalLength) / bboxHeight;
    }
    // Fallback
    const ratio = bboxHeight / frameHeight;
    return Math.max(50, (1.0 - ratio) * 500);
  }

  /**
   * Classify an obstacle into a proximity zone.
   *
   * Metric distance is the primary signal. Apparent size (bbox height as a
   * fraction of the frame) is only used as a fallback, because for a class
   * with a known real-world height it disagrees badly with the geometry —
   * an upright adult fills >60% of a 720p frame out to roughly 2.3m, which
   * used to force VERY CLOSE and meant nothing was ever reported SAFE.
   *
   * The one case where the metric estimate cannot be trusted is a truncated
   * box: when an object is clipped by the frame edge its pixel height
   * understates its true size, so the distance is overestimated. There the
   * apparent-size rule is re-enabled as an escalation.
   */
  _classifyZoneDynamic(estimatedCm, bbox, frameHeight, mode, hasKnownHeight = false) {
    const [, y, , h] = bbox;
    const veryCloseCm = mode === 'desktop' ? 30 : this._VERY_CLOSE_CM;
    const nearCm = mode === 'desktop' ? 60 : this._NEAR_CM;
    const veryCloseRatio = mode === 'desktop' ? 0.70 : this._VERY_CLOSE_RATIO;
    const nearRatio = mode === 'desktop' ? 0.40 : this._NEAR_RATIO;

    const ratio = h / frameHeight;
    const EDGE_PX = 4;
    const isTruncated = y <= EDGE_PX || (y + h) >= frameHeight - EDGE_PX;
    const useApparentSize = !hasKnownHeight || isTruncated;

    if (estimatedCm < veryCloseCm) return 'VERY CLOSE';
    if (useApparentSize && ratio > veryCloseRatio) return 'VERY CLOSE';
    if (estimatedCm < nearCm) return 'NEAR';
    if (useApparentSize && ratio > nearRatio) return 'NEAR';
    return 'SAFE';
  }

  _classifyDirection(centerX, frameWidth) {
    const third = frameWidth / 3;
    if (centerX < third) return 'LEFT';
    if (centerX > third * 2) return 'RIGHT';
    return 'CENTER';
  }

  _calculateDangerDynamic(estimatedCm, centerX, frameWidth, className, mode) {
    const maxDist = mode === 'desktop' ? 150 : 500;
    const distFactor = Math.max(0, 1.0 - estimatedCm / maxDist);
    const centerOffset = Math.abs(centerX - frameWidth / 2) / (frameWidth / 2);
    const centerFactor = 1.0 - centerOffset * 0.5;
    const knownH = this._knownHeights[className] || 50;
    const sizeFactor = Math.min(1.0, knownH / 200);
    return Math.min(1.0, Math.max(0, distFactor * 0.6 + centerFactor * 0.3 + sizeFactor * 0.1));
  }

  _getAlertLabel(zone) {
    const labels = {
      'SAFE': 'PATH CLEAR',
      'NEAR': 'OBSTACLE AHEAD',
      'VERY CLOSE': 'IMMEDIATE DANGER',
    };
    return labels[zone] || 'PATH CLEAR';
  }

  _emptyResult() {
    return {
      detectionCount: 0,
      alertZone: 'SAFE',
      alertLabel: 'PATH CLEAR',
      mostDangerous: null,
      detections: [],
    };
  }

  // ══════════════════════════════════════════════════════════════════════
  //  HUD RENDERING
  // ══════════════════════════════════════════════════════════════════════

  _drawHUD(ctx, w, h, results, t, isMirrored = false, mode = 'navigation') {
    ctx.save();

    // ── Grid ──
    this._drawGrid(ctx, w, h);

    // ── Safe Corridor / Navigation Arrow (only in navigation mode) ──
    if (results.length === 0 && mode === 'navigation') {
      this._drawSafeCorridor(ctx, w, h, t);
    } else if (mode === 'desktop') {
      // Draw desktop target crosshair overlay in background
      ctx.save();
      ctx.strokeStyle = 'rgba(0, 229, 255, 0.05)';
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(w / 2, h / 2, 80, 0, Math.PI * 2); ctx.stroke();
      ctx.beginPath(); ctx.arc(w / 2, h / 2, 160, 0, Math.PI * 2); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(w / 2 - 200, h / 2); ctx.lineTo(w / 2 + 200, h / 2); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(w / 2, h / 2 - 150); ctx.lineTo(w / 2, h / 2 + 150); ctx.stroke();
      ctx.restore();
    }

    // ── Scan line ──
    this._drawScanLine(ctx, w, h, t);

    // ── Draw ALL confirmed obstacles ──
    for (let i = results.length - 1; i >= 0; i--) {
      const isPrimary = (i === 0);
      this._drawDetectionBox(ctx, results[i], isPrimary, t, w, h, isMirrored);
    }

    // ── Danger flash ──
    const mostDangerous = results[0];
    if (mostDangerous && mostDangerous.zone === 'VERY CLOSE') {
      this._drawDangerFlash(ctx, w, h, t);
    }

    // ── Corner brackets ──
    const alertZone = mostDangerous ? mostDangerous.zone : 'SAFE';
    this._drawCornerBrackets(ctx, w, h, alertZone);

    // ── Header ──
    this._drawHeader(ctx, w, t);

    // ── Warning panel ──
    this._drawWarningPanel(ctx, w, mostDangerous, t, mode);

    // ── Direction indicators (live dynamic safety zones) ──
    this._drawDirectionIndicators(ctx, w, h, results, mostDangerous, t, isMirrored, mode);

    // ── Stats footer ──
    this._drawStatsFooter(ctx, w, h, results.length);

    // ── Distance legend ──
    this._drawDistanceLegend(ctx, w, h, mode);

    ctx.restore();
  }

  _drawGrid(ctx, w, h) {
    ctx.save();
    ctx.globalAlpha = 0.08;
    ctx.strokeStyle = '#405050';
    ctx.lineWidth = 0.5;
    const spacing = 40;
    for (let x = 0; x < w; x += spacing) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    }
    for (let y = 0; y < h; y += spacing) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    }
    ctx.restore();
  }

  _drawScanLine(ctx, w, h, t) {
    const cycle = (t % 3.0) / 3.0;
    const y = cycle * h;
    ctx.save();

    // Main line
    const grad = ctx.createLinearGradient(0, y, w, y);
    grad.addColorStop(0, 'transparent');
    grad.addColorStop(0.3, 'rgba(200, 255, 0, 0.5)');
    grad.addColorStop(0.7, 'rgba(200, 255, 0, 0.5)');
    grad.addColorStop(1, 'transparent');
    ctx.strokeStyle = grad;
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();

    // Trail
    ctx.globalAlpha = 0.1;
    ctx.strokeStyle = 'rgba(200, 255, 0, 0.3)';
    ctx.lineWidth = 1;
    for (let i = 1; i < 6; i++) {
      const ty = y - i * 3;
      if (ty >= 0) {
        ctx.beginPath(); ctx.moveTo(0, ty); ctx.lineTo(w, ty); ctx.stroke();
      }
    }
    ctx.restore();
  }

  _drawDetectionBox(ctx, result, isPrimary, t, canvasW, canvasH, isMirrored = false) {
    const { bbox, zone, class: className, confidence, estimatedCm, isMoving } = result;
    // COCO-SSD returns bbox as [x, y, w, h] array — destructure correctly
    const [x, y, w, h] = bbox;
    const colors = this._zoneColors[zone];
    const color = colors.main;
    const thickness = isPrimary ? 3 : 1.5;

    // Get mirrored horizontal coordinate for drawing
    const rx = isMirrored ? (canvasW - x - w) : x;

    ctx.save();

    // ── Glow or translucent fill ──
    if (isPrimary) {
      const pulse = 0.5 + 0.5 * Math.sin(t * 4);
      ctx.globalAlpha = 0.3 * pulse;
      ctx.strokeStyle = color;
      ctx.lineWidth = 6;
      ctx.strokeRect(rx - 2, y - 2, w + 4, h + 4);
      ctx.globalAlpha = 1;
    } else {
      ctx.globalAlpha = 0.15;
      ctx.fillStyle = color;
      ctx.fillRect(rx, y, w, h);
      ctx.globalAlpha = 0.6;
    }

    // ── Corner brackets ──
    const cornerLen = Math.min(15, w / 4, h / 4);
    ctx.strokeStyle = color;
    ctx.lineWidth = thickness;

    // Top-left
    ctx.beginPath(); ctx.moveTo(rx, y + cornerLen); ctx.lineTo(rx, y); ctx.lineTo(rx + cornerLen, y); ctx.stroke();
    // Top-right
    ctx.beginPath(); ctx.moveTo(rx + w - cornerLen, y); ctx.lineTo(rx + w, y); ctx.lineTo(rx + w, y + cornerLen); ctx.stroke();
    // Bottom-left
    ctx.beginPath(); ctx.moveTo(rx, y + h - cornerLen); ctx.lineTo(rx, y + h); ctx.lineTo(rx + cornerLen, y + h); ctx.stroke();
    // Bottom-right
    ctx.beginPath(); ctx.moveTo(rx + w - cornerLen, y + h); ctx.lineTo(rx + w, y + h); ctx.lineTo(rx + w, y + h - cornerLen); ctx.stroke();

    // ── Dashed connecting lines ──
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1;
    // Top
    ctx.beginPath(); ctx.moveTo(rx + cornerLen, y); ctx.lineTo(rx + w - cornerLen, y); ctx.stroke();
    // Bottom
    ctx.beginPath(); ctx.moveTo(rx + cornerLen, y + h); ctx.lineTo(rx + w - cornerLen, y + h); ctx.stroke();
    // Left
    ctx.beginPath(); ctx.moveTo(rx, y + cornerLen); ctx.lineTo(rx, y + h - cornerLen); ctx.stroke();
    // Right
    ctx.beginPath(); ctx.moveTo(rx + w, y + cornerLen); ctx.lineTo(rx + w, y + h - cornerLen); ctx.stroke();
    ctx.setLineDash([]);

    // ── Distance Ruler Ticks (Primary box only) ──
    if (isPrimary) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      const tickW = 5;
      for (let f = 0.25; f <= 0.75; f += 0.25) {
        const ty = y + h * f;
        ctx.beginPath();
        ctx.moveTo(rx, ty);
        ctx.lineTo(rx + tickW, ty);
        ctx.stroke();
      }
    }

    // ── Label ──
    const distM = (estimatedCm / 100).toFixed(1);
    const movingSuffix = isMoving ? ' | MOVING' : '';
    const label = `${className.toUpperCase()} | ${zone}${movingSuffix} | ${distM}m`;
    ctx.font = '600 11px "Inter", sans-serif';
    const labelMetrics = ctx.measureText(label);
    const labelW = labelMetrics.width + 12;
    const labelH = 20;
    const labelX = rx;
    const labelY = Math.max(y - 26, 4);

    // Label background
    ctx.fillStyle = 'rgba(15, 15, 15, 0.85)';
    ctx.fillRect(labelX, labelY, labelW, labelH);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.strokeRect(labelX, labelY, labelW, labelH);

    // Label text
    ctx.fillStyle = color;
    ctx.fillText(label, labelX + 6, labelY + 14);

    // Confidence
    const confLabel = `${(confidence * 100).toFixed(0)}%`;
    ctx.font = '500 10px "Inter", sans-serif';
    ctx.fillStyle = color;
    const confMetrics = ctx.measureText(confLabel);
    ctx.fillText(confLabel, rx + w - confMetrics.width - 2, y + h + 14);

    // ── Crosshair and Motion Vector on Primary ──
    if (isPrimary) {
      const rcx = isMirrored ? (canvasW - result.centerX) : result.centerX;
      const cy = result.centerY;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(rcx - 10, cy); ctx.lineTo(rcx + 10, cy); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(rcx, cy - 10); ctx.lineTo(rcx, cy + 10); ctx.stroke();
      ctx.beginPath(); ctx.arc(rcx, cy, 12, 0, Math.PI * 2); ctx.stroke();

      // Velocity Arrow for moving obstacles
      if (isMoving) {
        ctx.strokeStyle = '#ff3b30'; // Dynamic action red vector
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(rcx, cy);
        const arrowX = isMirrored ? (rcx - 25) : (rcx + 25);
        ctx.lineTo(arrowX, cy - 15);
        ctx.stroke();

        ctx.fillStyle = '#ff3b30';
        ctx.beginPath();
        ctx.arc(arrowX, cy - 15, 3.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    ctx.restore();
  }

  _drawDangerFlash(ctx, w, h, t) {
    const pulse = 0.15 + 0.15 * Math.sin(t * 6);
    ctx.save();

    // Red border
    ctx.globalAlpha = pulse;
    ctx.strokeStyle = '#ff0000';
    ctx.lineWidth = 8;
    ctx.strokeRect(4, 4, w - 8, h - 8);

    // Vignette
    const grad = ctx.createRadialGradient(w / 2, h / 2, w * 0.3, w / 2, h / 2, w * 0.7);
    grad.addColorStop(0, 'transparent');
    grad.addColorStop(1, `rgba(200, 0, 0, ${pulse * 0.4})`);
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    ctx.restore();
  }

  _drawSafeCorridor(ctx, w, h, t) {
    ctx.save();

    const horizonY = h * 0.4;
    const horizonW = w * 0.1;
    const bottomW = w * 0.5;

    const grad = ctx.createLinearGradient(0, horizonY, 0, h);
    grad.addColorStop(0, 'rgba(0, 255, 128, 0.0)');
    grad.addColorStop(0.5, 'rgba(0, 255, 128, 0.05)');
    grad.addColorStop(1, 'rgba(0, 255, 128, 0.15)');

    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(w / 2 - horizonW / 2, horizonY);
    ctx.lineTo(w / 2 + horizonW / 2, horizonY);
    ctx.lineTo(w / 2 + bottomW / 2, h - 50);
    ctx.lineTo(w / 2 - bottomW / 2, h - 50);
    ctx.closePath();
    ctx.fill();

    // Corridor borders
    ctx.strokeStyle = 'rgba(0, 255, 128, 0.4)';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([8, 6]);

    ctx.beginPath();
    ctx.moveTo(w / 2 - horizonW / 2, horizonY);
    ctx.lineTo(w / 2 - bottomW / 2, h - 50);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(w / 2 + horizonW / 2, horizonY);
    ctx.lineTo(w / 2 + bottomW / 2, h - 50);
    ctx.stroke();

    // Flowing safe navigation arrow
    const pulseY = (h - 80) - ((t * 40) % 60);
    const arrowAlpha = 1.0 - ((t * 40) % 60) / 60;

    ctx.strokeStyle = `rgba(0, 255, 128, ${arrowAlpha * 0.6})`;
    ctx.lineWidth = 3;
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(w / 2 - 12, pulseY + 8);
    ctx.lineTo(w / 2, pulseY);
    ctx.lineTo(w / 2 + 12, pulseY + 8);
    ctx.stroke();

    ctx.restore();
  }

  _drawCornerBrackets(ctx, w, h, alertZone) {
    const colors = this._zoneColors[alertZone];
    const color = colors.main;
    const len = 30;
    const m = 8;

    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;

    // Top-left
    ctx.beginPath(); ctx.moveTo(m, m + len); ctx.lineTo(m, m); ctx.lineTo(m + len, m); ctx.stroke();
    // Top-right
    ctx.beginPath(); ctx.moveTo(w - m - len, m); ctx.lineTo(w - m, m); ctx.lineTo(w - m, m + len); ctx.stroke();
    // Bottom-left
    ctx.beginPath(); ctx.moveTo(m, h - m - len); ctx.lineTo(m, h - m); ctx.lineTo(m + len, h - m); ctx.stroke();
    // Bottom-right
    ctx.beginPath(); ctx.moveTo(w - m - len, h - m); ctx.lineTo(w - m, h - m); ctx.lineTo(w - m, h - m - len); ctx.stroke();

    ctx.restore();
  }

  _drawHeader(ctx, w, t) {
    ctx.save();

    // Blinking dot
    if (Math.floor(t * 2) % 2 === 0) {
      ctx.fillStyle = '#00ff80';
      ctx.beginPath(); ctx.arc(25, 30, 4, 0, Math.PI * 2); ctx.fill();
    }

    // Branding
    ctx.font = '700 14px "Inter", sans-serif';
    ctx.fillStyle = '#dce0e8';
    ctx.fillText('BLIND GLASSES', 38, 35);

    ctx.font = '400 10px "Inter", sans-serif';
    ctx.fillStyle = '#ffb400';
    ctx.fillText('v1.0', 130, 35);

    // Timestamp
    const ts = new Date().toLocaleTimeString();
    ctx.font = '400 10px "JetBrains Mono", monospace';
    ctx.fillStyle = '#8a8aaa';
    const tsW = ctx.measureText(ts).width;
    ctx.fillText(ts, w - tsW - 20, 48);

    ctx.restore();
  }

  _getWarningTextAndIcon(mostDangerous, mode = 'navigation', frameWidth = 640) {
    if (!mostDangerous) {
      return mode === 'desktop' ? { label: 'DESK AREA CLEAR', icon: '✓' } : { label: 'SAFE PATH', icon: '✓' };
    }

    let label = 'OBJECT AHEAD';
    let icon = '⚠';

    if (mode === 'desktop') {
      if (mostDangerous.zone === 'VERY CLOSE') {
        label = `CLOSE: ${mostDangerous.class.toUpperCase()}`;
        icon = '🛑';
      } else {
        label = `DETECTED: ${mostDangerous.class.toUpperCase()}`;
        icon = '🔍';
      }
    } else {
      // Use _buildAlertLabel for consistency with analyze() output
      label = this._buildAlertLabel(mostDangerous, {LEFT: null, CENTER: null, RIGHT: null}, frameWidth);

      // Map label to appropriate icon
      if (label.includes('STOP') || label.includes('BLOCKED')) {
        icon = '🛑';
      } else if (label.includes('CAUTION') || label.includes('MOVING')) {
        icon = '⚠';
      } else if (label.includes('SLOW') || label.includes('WATCH')) {
        icon = '🪜';
      } else if (label.includes('LEFT')) {
        icon = '◀';
      } else if (label.includes('RIGHT')) {
        icon = '▶';
      } else if (label.includes('PERSON')) {
        icon = '🚶';
      }
    }

    return { label, icon };
  }


  _drawWarningPanel(ctx, w, mostDangerous, t, mode = 'navigation') {
    const { label, icon } = this._getWarningTextAndIcon(mostDangerous, mode, w);
    const zone = mostDangerous ? mostDangerous.zone : 'SAFE';
    const colors = this._zoneColors[zone];

    const panelW = 280;
    const panelH = 50;
    const px = (w - panelW) / 2;
    const py = 10;

    ctx.save();

    // Background
    ctx.fillStyle = 'rgba(15, 15, 15, 0.75)';
    ctx.fillRect(px, py, panelW, panelH);

    // Border
    if (zone === 'VERY CLOSE') {
      const pulse = 0.5 + 0.5 * Math.sin(t * 6);
      ctx.globalAlpha = pulse;
    }
    ctx.strokeStyle = colors.main;
    ctx.lineWidth = zone === 'VERY CLOSE' ? 2 : 1;
    ctx.strokeRect(px, py, panelW, panelH);
    ctx.globalAlpha = 1;

    // Alert text
    const alertText = `${icon} ${label}`;
    ctx.font = '700 13px "Inter", sans-serif';
    ctx.fillStyle = colors.main;
    const textW = ctx.measureText(alertText).width;
    ctx.fillText(alertText, px + (panelW - textW) / 2, py + 22);

    // Object info
    if (mostDangerous) {
      const info = `${mostDangerous.class.toUpperCase()} — ${mostDangerous.direction}`;
      ctx.font = '400 10px "Inter", sans-serif';
      ctx.fillStyle = '#dce0e8';
      const infoW = ctx.measureText(info).width;
      ctx.fillText(info, px + (panelW - infoW) / 2, py + 40);
    }

    ctx.restore();
  }

  _drawDirectionIndicators(ctx, w, h, results, mostDangerous, t, isMirrored = false, mode = 'navigation') {
    const barH = 30;
    const barY = h - barH - 12;
    const sectionW = w / 3;
    const dirs = ['LEFT', 'CENTER', 'RIGHT'];
    const arrows = mode === 'desktop' ? ['LEFT DESK', 'CENTER DESK', 'RIGHT DESK'] : ['<< LEFT', '[ CENTER ]', 'RIGHT >>'];

    const closestPerDir = { LEFT: null, CENTER: null, RIGHT: null };
    for (const r of (results || [])) {
      if (!closestPerDir[r.direction] || r.estimatedCm < closestPerDir[r.direction].estimatedCm) {
        closestPerDir[r.direction] = r;
      }
    }

    ctx.save();

    dirs.forEach((dir, i) => {
      // Map screen column index to data direction
      // Screen column index 0 corresponds to data 'LEFT'
      let dataDir = dir;
      const sx = i * sectionW;
      const obstacle = closestPerDir[dataDir];
      const isActive = mostDangerous && dataDir === mostDangerous.direction;

      let bg = 'rgba(15, 15, 15, 0.45)';
      let textColor = '#8a8aaa';
      let border = 'rgba(64, 80, 80, 0.3)';

      if (obstacle) {
        const colors = this._zoneColors[obstacle.zone];
        bg = colors.glow;
        textColor = colors.main;
        border = colors.main;
      }

      ctx.fillStyle = bg;
      ctx.fillRect(sx + 2, barY, sectionW - 4, barH);

      if (obstacle) {
        ctx.strokeStyle = border;
        ctx.lineWidth = isActive ? 2 : 1;
        ctx.strokeRect(sx + 2, barY, sectionW - 4, barH);
      }

      ctx.font = `${isActive ? '700' : '400'} 11px "Inter", sans-serif`;
      ctx.fillStyle = isActive ? '#ffffff' : textColor;
      const label = arrows[i];
      const tw = ctx.measureText(label).width;
      ctx.fillText(label, sx + (sectionW - tw) / 2, barY + barH / 2 + 4);

      if (i > 0) {
        ctx.strokeStyle = '#405050';
        ctx.lineWidth = 0.5;
        ctx.beginPath(); ctx.moveTo(sx, barY + 4); ctx.lineTo(sx, barY + barH - 4); ctx.stroke();
      }
    });

    ctx.restore();
  }

  _drawStatsFooter(ctx, w, h, count) {
    ctx.save();
    const y = h - 55;

    ctx.font = '500 11px "Inter", sans-serif';
    ctx.fillStyle = '#dce0e8';
    ctx.fillText(`DETECTIONS: ${count}`, 18, y);

    ctx.font = '400 9px "JetBrains Mono", monospace';
    ctx.fillStyle = '#ffb400';
    ctx.fillText('MODEL: YOLOv8n | Navigation Mode', 18, y + 16);

    ctx.restore();
  }

  _drawDistanceLegend(ctx, w, h, mode = 'navigation') {
    ctx.save();
    const lx = w - 160;
    let ly = h - 80;

    const items = mode === 'desktop' ? [
      { color: '#00ff80', label: 'SAFE (>0.6m)' },
      { color: '#ffc800', label: 'NEAR (0.3-0.6m)' },
      { color: '#ff4040', label: 'V.CLOSE (<0.3m)' },
    ] : [
      { color: '#00ff80', label: 'SAFE (>2.0m)' },
      { color: '#ffc800', label: 'NEAR (1.0-2.0m)' },
      { color: '#ff4040', label: 'V.CLOSE (<1.0m)' },
    ];

    items.forEach(({ color, label }) => {
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(lx, ly, 4, 0, Math.PI * 2); ctx.fill();
      ctx.font = '400 10px "Inter", sans-serif';
      ctx.fillText(label, lx + 10, ly + 4);
      ly += 16;
    });

    ctx.restore();
  }

  /**
   * Detect a flat, featureless surface filling the walkable part of the view.
   *
   * This is a weak signal and is treated as such. Three guards keep it from
   * fabricating alerts:
   *  1. Only the lower-centre of the frame is sampled. Ceilings, skies and
   *     blank upper walls are legitimately flat and are not obstacles.
   *  2. Uniformity is measured as the *fraction* of near-identical neighbour
   *     pairs, not the mean gradient, so a single strong edge in an otherwise
   *     blank view still counts as texture.
   *  3. The condition must hold for _WALL_CONFIRM_FRAMES consecutive frames,
   *     so motion blur, a passing shadow or one dim frame cannot trigger it.
   *
   * Note that a camera fundamentally cannot range a textureless surface — a
   * blank wall at 0.3m and one at 5m look identical. The caller must therefore
   * treat a true return as "something featureless ahead, slow down", and rely
   * on the ultrasonic sensor for an actual distance. See analyze().
   */
  _detectWall(video, width, height) {
    try {
      if (!video) { this._wallStreak = 0; return false; }
      if (video.readyState !== undefined && video.readyState < 2) {
        this._wallStreak = 0;
        return false;
      }

      const S = 64;
      if (!this._offscreenCanvas) {
        this._offscreenCanvas = document.createElement('canvas');
        this._offscreenCanvas.width = S;
        this._offscreenCanvas.height = S;
        this._offscreenCtx = this._offscreenCanvas.getContext('2d', { willReadFrequently: true });
      }

      // Sample the centre 50% horizontally, and 25%–90% vertically: the band
      // you would actually walk into, excluding ceiling and immediate floor.
      const sx = width * 0.25, sw = width * 0.50;
      const sy = height * 0.25, sh = height * 0.65;
      this._offscreenCtx.drawImage(video, sx, sy, sw, sh, 0, 0, S, S);
      const data = this._offscreenCtx.getImageData(0, 0, S, S).data;

      const pixelCount = S * S;
      const luminance = new Float32Array(pixelCount);
      let totalLuminance = 0;

      for (let i = 0; i < pixelCount; i++) {
        const lum = 0.299 * data[i * 4] + 0.587 * data[i * 4 + 1] + 0.114 * data[i * 4 + 2];
        luminance[i] = lum;
        totalLuminance += lum;
      }

      const avgLuminance = totalLuminance / pixelCount;

      // A pitch-black (covered lens) or blown-out frame is uniform for reasons
      // that have nothing to do with an obstacle.
      if (avgLuminance < 22 || avgLuminance > 245) {
        this._wallStreak = 0;
        return false;
      }

      // Fraction of neighbouring pixel pairs that are essentially identical.
      const FLAT_PAIR_DIFF = 3.0;
      let flatPairs = 0;
      let pairs = 0;

      for (let y = 0; y < S; y++) {
        for (let x = 0; x < S; x++) {
          const idx = y * S + x;
          if (x < S - 1) {
            if (Math.abs(luminance[idx] - luminance[idx + 1]) < FLAT_PAIR_DIFF) flatPairs++;
            pairs++;
          }
          if (y < S - 1) {
            if (Math.abs(luminance[idx] - luminance[idx + S]) < FLAT_PAIR_DIFF) flatPairs++;
            pairs++;
          }
        }
      }

      const flatFraction = flatPairs / pairs;
      const isUniform = flatFraction > 0.985;

      this._wallStreak = isUniform ? this._wallStreak + 1 : 0;
      return this._wallStreak >= this._WALL_CONFIRM_FRAMES;
    } catch (e) {
      console.warn("[NeuroLens] Wall detection error:", e);
      this._wallStreak = 0;
      return false;
    }
  }

  // ══════════════════════════════════════════════════════════════════════
  //  CONTEXT-AWARE DIRECTION GUIDANCE
  // ══════════════════════════════════════════════════════════════════════

  _buildAlertLabel(mostDangerous, closestPerDir, canvasWidth) {
    if (!mostDangerous) return 'SAFE PATH';

    const obj = mostDangerous;
    const name = obj.class.toUpperCase();

    // Special cases first
    // Only claim STOP when a sensor actually ranged the surface; a camera
    // alone cannot tell a blank wall at 0.3m from one at 5m.
    if (obj.class === 'wall') {
      return obj.zone === 'VERY CLOSE'
        ? 'DANGER: WALL AHEAD — STOP'
        : 'WALL AHEAD — SLOW';
    }
    if (obj.class === 'step down / stairs') return 'STEP DOWN AHEAD — SLOW';
    if (obj.isPerson) return 'PERSON AHEAD — SLOW DOWN';
    if (obj.isMoving) return `CAUTION — ${name} MOVING`;

    // Determine which sides are blocked (NEAR or VERY CLOSE counts as blocked)
    const blockedZones = new Set(['NEAR', 'VERY CLOSE']);
    const leftBlocked  = closestPerDir['LEFT']   && blockedZones.has(closestPerDir['LEFT'].zone);
    const rightBlocked = closestPerDir['RIGHT']  && blockedZones.has(closestPerDir['RIGHT'].zone);

    if (obj.zone === 'VERY CLOSE' && obj.estimatedCm < 50) {
      // Extremely close — urgent stop variant
      if (!leftBlocked && rightBlocked)  return `${name} — MOVE LEFT`;
      if (!rightBlocked && leftBlocked)  return `${name} — MOVE RIGHT`;
      if (!leftBlocked && !rightBlocked) return `${name} — MOVE RIGHT`;
      return `${name} — STOP`;
    }

    if (obj.direction === 'CENTER') {
      if (!leftBlocked && rightBlocked)  return `${name} AHEAD — MOVE LEFT`;
      if (!rightBlocked && leftBlocked)  return `${name} AHEAD — MOVE RIGHT`;
      if (!leftBlocked && !rightBlocked) return `${name} AHEAD — MOVE RIGHT`;
      return `${name} AHEAD — STOP`;
    }

    if (obj.direction === 'LEFT') {
      if (!rightBlocked) return `${name} LEFT — MOVE RIGHT`;
      return `${name} LEFT — STOP`;
    }

    if (obj.direction === 'RIGHT') {
      if (!leftBlocked) return `${name} RIGHT — MOVE LEFT`;
      return `${name} RIGHT — STOP`;
    }

    return `${name} AHEAD`;
  }

  // ══════════════════════════════════════════════════════════════════════
  //  NON-MAX SUPPRESSION (YOLOv8n post-processing)
  // ══════════════════════════════════════════════════════════════════════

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
}
