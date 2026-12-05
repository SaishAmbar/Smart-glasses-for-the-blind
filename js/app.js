import { NeuroLensAnalyzer } from './neurolens-analyzer.js?v=12';

// ── DOM Elements ──
const $ = id => document.getElementById(id);

const DOM = {
  webcam: $('webcam'),
  canvas: $('overlayCanvas'),
  loadingOverlay: $('loadingOverlay'),
  permissionScreen: $('permissionScreen'),
  startBtn: $('startBtn'),
  errorMsg: $('errorMsg'),
  fpsCounter: $('fpsCounter'),
  resolution: $('resolution'),
  scanLine: $('scanLine'),
  
  // Controls
  btnLaptopCam: $('btnLaptopCam'),
  btnPiCam: $('btnPiCam'),
  sensorStatusPill: $('sensorStatusPill'),
  
  // Threat Panel
  nlAlertZone: $('nlAlertZone'),
  nlThreatCard: $('nlThreatCard'),
  nlSafeCard: $('nlSafeCard'),
  nlThreatName: $('nlThreatName'),
  nlThreatDist: $('nlThreatDist'),
  nlThreatDir: $('nlThreatDir'),
  nlThreatDanger: $('nlThreatDanger'),
  nlAlertLabel: $('nlAlertLabel'),
  nlAlertSub: $('nlAlertSub'),
  
  // List Panel
  nlDetectionCount: $('nlDetectionCount'),
  nlDetectionsList: $('nlDetectionsList'),
  
  // Settings
  nlAudioToggleInput: $('nlAudioToggleInput'),
  nlModeSelect: $('nlModeSelect'),
};


// ── Pi Camera Config ──
const PI_STREAM_URL = 'http://10.18.99.112:5001/stream';

// Horizontal field of view of each camera, in degrees. Distance estimation
// derives focal length from these, so an inaccurate value scales every
// reported distance by a constant factor. Measure per device if possible:
// place an object of known width W at a known distance D filling fraction f
// of the frame width, then HFOV = 2 * atan(W / (2 * D * f)).
const LAPTOP_CAM_HFOV_DEG = 78;
const PI_CAM_HFOV_DEG = 78;   // TODO: set to your Pi module's spec (v2 ≈ 62°, Camera Module 3 Wide ≈ 102°)

// ── Ultrasonic Client ──
class UltrasonicClient {
  constructor(host = 'raspberrypi.local', port = 8765) {
    this._url = `ws://${host}:${port}`;
    this._distanceCm = null;
    this._connected = false;
    this._ws = null;
    this._reconnectDelay = 3000;
  }
  start() { this._connect(); }
  get distanceCm() { return this._distanceCm; }
  get connected() { return this._connected; }
  
  _connect() {
    try {
      this._ws = new WebSocket(this._url);
      this._ws.onopen = () => { this._connected = true; this._updateStatusPill(); };
      this._ws.onmessage = (event) => {
        const data = JSON.parse(event.data);
        if (typeof data.distance_cm === 'number') {
          this._distanceCm = data.distance_cm;
          this._updateStatusPill();
        }
      };
      this._ws.onclose = () => {
        this._connected = false; this._distanceCm = null;
        this._updateStatusPill();
        setTimeout(() => this._connect(), this._reconnectDelay);
      };
      this._ws.onerror = () => { this._ws.close(); };
    } catch (e) { setTimeout(() => this._connect(), this._reconnectDelay); }
  }
  
  _updateStatusPill() {
    if (!DOM.sensorStatusPill) return;
    const indicator = DOM.sensorStatusPill.querySelector('.status-indicator');
    const text = DOM.sensorStatusPill.querySelector('span');
    
    if (this._connected && this._distanceCm !== null) {
      const m = (this._distanceCm / 100).toFixed(1);
      text.textContent = `Sensor · ${m}m`;
      indicator.className = 'status-indicator online';
    } else {
      text.textContent = 'Sensor offline · camera est.';
      indicator.className = 'status-indicator offline';
    }
  }
}

const ultrasonic = new UltrasonicClient('10.18.99.112', 8765);ultrasonic.start();

// ── State ──
let animFrameId = null;
let lastFrameTime = 0;
let frameCount = 0;
let fpsTime = 0;
let currentFps = 0;
let neurolensLoading = false;
window.nlAudioEnabled = false;
let _inferring = false;
let _skipFrame = 0;

let usePiCamera = false;
let piImgEl = null;
let piFrameCanvas = null;
let piFrameCtx = null;
let piFrameLoopId = null;
let cameraSwitching = false;

const neurolensAnalyzer = new NeuroLensAnalyzer();

// ── Settings Listeners ──
if (DOM.nlAudioToggleInput) {
  DOM.nlAudioToggleInput.addEventListener('change', (e) => {
    window.nlAudioEnabled = e.target.checked;
    if (!window.nlAudioEnabled && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
  });
}

// ── Camera Switching ──
function stopCurrentStream() {
  if (DOM.webcam.srcObject) {
    const stream = DOM.webcam.srcObject;
    DOM.webcam.pause();
    DOM.webcam.srcObject = null;
    if (stream && typeof stream.getTracks === 'function') {
      stream.getTracks().forEach(track => track.stop());
    }
  }
  DOM.webcam.removeAttribute('src');
  DOM.webcam.load();

  if (piFrameLoopId) {
    cancelAnimationFrame(piFrameLoopId);
    piFrameLoopId = null;
  }
  if (piImgEl) {
    piImgEl.onload = null;
    piImgEl.onerror = null;
    piImgEl.src = 'about:blank';
    piImgEl = null;
  }
  if (piFrameCtx && piFrameCanvas) {
    piFrameCtx.clearRect(0, 0, piFrameCanvas.width, piFrameCanvas.height);
  }
  piFrameCanvas = null;
  piFrameCtx = null;
}

// The laptop webcam faces the user, so its raw image is laterally inverted
// relative to them: an object on their right lands on the left of the frame.
// Mirror the video element so the preview reads naturally, and let the
// analyzer mirror box coordinates to match (isMirrored in detectLoop).
//
// The overlay canvas must NOT be CSS-mirrored — it carries text labels, which
// would come out backwards. That is why the analyzer flips box coordinates in
// JS instead. Mirror exactly one of the two, never both.
//
// The Pi camera faces outward and needs no inversion at all.
function applyMirrorStyles() {
  DOM.webcam.style.transform = usePiCamera ? 'scaleX(1)' : 'scaleX(-1)';
  DOM.canvas.style.transform = 'scaleX(1)';
}

async function handleCameraSwitch(targetIsPi) {
  if (usePiCamera === targetIsPi) return;
  usePiCamera = targetIsPi;
  cameraSwitching = true;

  if (usePiCamera) {
    DOM.btnPiCam.classList.add('active');
    DOM.btnLaptopCam.classList.remove('active');
  } else {
    DOM.btnLaptopCam.classList.add('active');
    DOM.btnPiCam.classList.remove('active');
  }
  applyMirrorStyles();


  neurolensAnalyzer.setCameraFov(usePiCamera ? PI_CAM_HFOV_DEG : LAPTOP_CAM_HFOV_DEG);

  try {
    stopCurrentStream();
    if (usePiCamera) {
      await startPiCameraStream();
    } else {
      await startLaptopCameraStream();
    }

    const vw = usePiCamera ? piFrameCanvas.width : DOM.webcam.videoWidth;
    const vh = usePiCamera ? piFrameCanvas.height : DOM.webcam.videoHeight;
    DOM.canvas.width = vw;
    DOM.canvas.height = vh;
    DOM.resolution.textContent = `${vw}×${vh}`;
  } catch (err) {
    console.error("Camera switch error:", err);
  } finally {
    cameraSwitching = false;
  }
}

DOM.btnLaptopCam.addEventListener('click', () => handleCameraSwitch(false));
DOM.btnPiCam.addEventListener('click', () => handleCameraSwitch(true));

// ── Start App ──
DOM.startBtn.addEventListener('click', async () => {
  DOM.startBtn.disabled = true;
  DOM.startBtn.textContent = 'Starting...';
  DOM.errorMsg.style.display = 'none';

  try {
    await startCamera();
  } catch (err) {
    DOM.errorMsg.textContent = `Camera error: ${err.message}`;
    DOM.errorMsg.style.display = 'block';
    DOM.startBtn.disabled = false;
    DOM.startBtn.textContent = 'Retry';
  }
});

async function startCamera() {
  neurolensAnalyzer.setCameraFov(usePiCamera ? PI_CAM_HFOV_DEG : LAPTOP_CAM_HFOV_DEG);
  applyMirrorStyles();

  if (usePiCamera) {
    await startPiCameraStream();
  } else {
    await startLaptopCameraStream();
  }

  const vw = usePiCamera ? piFrameCanvas.width : DOM.webcam.videoWidth;
  const vh = usePiCamera ? piFrameCanvas.height : DOM.webcam.videoHeight;
  DOM.canvas.width = vw;
  DOM.canvas.height = vh;
  DOM.resolution.textContent = `${vw}×${vh}`;

  DOM.permissionScreen.classList.add('hidden');
  
  if (!neurolensAnalyzer.isLoaded && !neurolensLoading) {
    neurolensLoading = true;
    try {
      await neurolensAnalyzer.loadModel();
      neurolensLoading = false;
    } catch (err) {
      neurolensLoading = false;
      console.error(err);
    }
  }

  DOM.loadingOverlay.classList.add('hidden');
  DOM.scanLine.style.display = 'block';
  
  requestAnimationFrame(detectLoop);
}

async function startLaptopCameraStream() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
    audio: false,
  });
  DOM.webcam.srcObject = stream;
  await new Promise(r => { DOM.webcam.onloadedmetadata = r; });
  await DOM.webcam.play();
}

async function startPiCameraStream() {
  const PI_HOST = PI_STREAM_URL.replace('/stream', '');
  try {
    await fetch(PI_HOST, { mode: 'cors' });
  } catch (err) {
    console.warn('Pi reachability check failed, attempting stream anyway...');
  }

  piFrameCanvas = document.createElement('canvas');
  piFrameCanvas.width = 1;
  piFrameCanvas.height = 1;
  piFrameCtx = piFrameCanvas.getContext('2d');

  piImgEl = new Image();
  piImgEl.crossOrigin = 'anonymous';

  let firstFrameReceived = false;
  piImgEl.onerror = () => console.error('Pi MJPEG error');
  piImgEl.src = PI_STREAM_URL;

  (function drawPiFrame() {
    if (!piImgEl) return;
    try {
      if (piImgEl.naturalWidth > 0) {
        if (piFrameCanvas.width !== piImgEl.naturalWidth || piFrameCanvas.height !== piImgEl.naturalHeight) {
          piFrameCanvas.width = piImgEl.naturalWidth;
          piFrameCanvas.height = piImgEl.naturalHeight;
        }
        piFrameCtx.drawImage(piImgEl, 0, 0);
        firstFrameReceived = true;
      }
    } catch (e) {}
    piFrameLoopId = requestAnimationFrame(drawPiFrame);
  })();

  await new Promise((resolve, reject) => {
    let attempts = 0;
    const check = () => {
      if (firstFrameReceived) resolve();
      else if (attempts > 50) reject(new Error('Timeout'));
      else { attempts++; setTimeout(check, 100); }
    };
    check();
  });

  const canvasStream = piFrameCanvas.captureStream(30);
  DOM.webcam.srcObject = canvasStream;
  DOM.canvas.width = piFrameCanvas.width;
  DOM.canvas.height = piFrameCanvas.height;
  await DOM.webcam.play();
}

// ── Main Loop ──
function detectLoop(timestamp) {
  if (cameraSwitching || DOM.webcam.readyState < 2 || timestamp === lastFrameTime) {
    animFrameId = requestAnimationFrame(detectLoop);
    return;
  }
  lastFrameTime = timestamp;

  frameCount++;
  if (timestamp - fpsTime >= 1000) {
    currentFps = frameCount;
    frameCount = 0;
    fpsTime = timestamp;
    DOM.fpsCounter.textContent = `${currentFps} FPS`;
  }

  const ctx = DOM.canvas.getContext('2d');
  ctx.clearRect(0, 0, DOM.canvas.width, DOM.canvas.height);

  if (neurolensAnalyzer.isLoaded && !_inferring) {
    _skipFrame = (_skipFrame + 1) % 2;
    if (_skipFrame === 0) { // run inference every 2nd frame
      _inferring = true;
      const obstacleMode = DOM.nlModeSelect ? DOM.nlModeSelect.value : 'navigation';
      // isMirrored=true for laptop front-facing webcam: raw pixel LEFT = screen RIGHT
      // isMirrored=false for Pi rear camera (no lateral inversion)
      const isMirrored = !usePiCamera;
      neurolensAnalyzer.analyze(
        DOM.webcam, ctx, DOM.canvas.width, DOM.canvas.height,
        isMirrored, obstacleMode, { ultrasonicCm: ultrasonic.distanceCm }
      ).then(result => {
        updateUI(result);
        _inferring = false;
      }).catch(() => { _inferring = false; });
    }
  }

  animFrameId = requestAnimationFrame(detectLoop);
}

// ── UI Updates ──
function updateUI(result) {
  if (!result) return;
  DOM.nlDetectionCount.textContent = result.detectionCount;

  // Update Badge
  DOM.nlAlertZone.className = `alert-badge ${result.alertZone.toLowerCase().replace(' ', '-')}`;
  DOM.nlAlertZone.textContent = result.alertZone;
  
  DOM.nlAlertLabel.textContent = result.alertLabel;
  DOM.nlAlertSub.textContent = result.detectionCount > 0 ? `${result.detectionCount} objects tracked` : 'No obstacles detected';

  if (result.mostDangerous) {
    DOM.nlThreatCard.classList.remove('hidden');
    DOM.nlSafeCard.style.display = 'none';
    
    DOM.nlThreatName.textContent = result.mostDangerous.class;
    DOM.nlThreatDist.textContent = `${result.mostDangerous.distanceM}`; // distanceM already includes m (sensor) / m (est) from analyzer
    DOM.nlThreatDir.textContent = result.mostDangerous.direction;
    DOM.nlThreatDanger.textContent = result.mostDangerous.dangerScore;
    
    // Audio
    if (window.nlAudioEnabled && !result.cooldownActive && 'speechSynthesis' in window) {
      if (result.alertZone === 'VERY CLOSE' || result.alertZone === 'NEAR') {
        // Don't queue new speech if one is already playing
        if (!window.speechSynthesis.speaking) {
          window.speechSynthesis.cancel(); // clear any stale queue
          const msg = new SpeechSynthesisUtterance(result.alertLabel);
          msg.rate = 1.0; // natural pace — was 1.5 which felt too rapid
          msg.pitch = result.alertZone === 'VERY CLOSE' ? 1.5 : 1.0;
          msg.volume = 1.0;
          window.speechSynthesis.speak(msg);
        }
      }
    }
  } else {
    DOM.nlThreatCard.classList.add('hidden');
    DOM.nlSafeCard.style.display = 'flex';
  }

  // Update List
  DOM.nlDetectionsList.innerHTML = '';
  if (result.detections.length === 0) {
    DOM.nlDetectionsList.innerHTML = '<div class="empty-state">No objects in view</div>';
  } else {
    result.detections.forEach(d => {
      const item = document.createElement('div');
      item.className = `list-item zone-${d.zone.toLowerCase().replace(' ', '')}`;
      item.innerHTML = `
        <span class="item-name">${d.class} ${d.isMoving ? '<span style="color:var(--text-highlight);font-size:0.7em;">(MOVING)</span>' : ''}</span>
        <span class="item-dist">${d.distanceM}</span>
        <span class="item-conf">${d.confidence}</span>
      `;
      DOM.nlDetectionsList.appendChild(item);
    });
  }
}