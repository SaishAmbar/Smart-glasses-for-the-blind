import re

# 1. Update index.html
with open('index.html', 'r', encoding='utf-8') as f:
    html = f.read()

html = re.sub(r'<script type="importmap">.*?</script>', '', html, flags=re.DOTALL)
html = re.sub(r'<title>.*?</title>', '<title>NeuroLens — Obstacle Detection</title>', html)
html = html.replace('through emotion, focus, and gesture recognition', 'by warning you about obstacles in real-time')
html = html.replace('detect emotions, track focus, and read sign language', 'detect obstacles and estimate distances')
html = html.replace('Use the tabs to switch between Emotion, Focus, Sign Language, and Obstacle detection.', 'NeuroLens is now ready to detect obstacles and help you navigate safely.')
html = re.sub(r'<!-- Mode Selector Tabs -->.*?</div>', '', html, flags=re.DOTALL)
html = re.sub(r'<!-- Emotion Panel -->.*?<!-- NeuroLens', '<!-- NeuroLens', html, flags=re.DOTALL)
html = re.sub(r'<!-- Text Scanner Panel -->.*?(?=</aside>)', '', html, flags=re.DOTALL)
html = re.sub(r'// ── MODE TAB SWITCHING ──.*?// ── CALM ZONE LOGIC ──', '', html, flags=re.DOTALL)
html = re.sub(r'// ── CALM ZONE LOGIC ──.*?(?=</script>\s*</body>)', '', html, flags=re.DOTALL)
html = html.replace('id="obstaclePanel" data-mode="neurolens" style="display:none;"', 'id="obstaclePanel" data-mode="neurolens"')
html = html.replace('<div class="header-status">', '<div class="header-status">\n        <span class="sensor-pill sensor-offline" id="sensorStatusPill">🔴 Sensor offline · camera est.</span>')

with open('index.html', 'w', encoding='utf-8') as f:
    f.write(html)

# 2. Update app.js
with open('js/app.js', 'r', encoding='utf-8') as f:
    js = f.read()

js = re.sub(r'import \{ (EmotionAnalyzer|FocusAnalyzer|SignLanguageAnalyzer|VisualQualityAnalyzer|TextScanner) \}.*?;\n', '', js)
js = re.sub(r'import \{ FilesetResolver.*?;\n', '', js, flags=re.DOTALL)
js = re.sub(r'// ── MediaPipe Initializers ──.*?// ── Camera Setup ──', '// ── Camera Setup ──\n', js, flags=re.DOTALL)

ultrasonic_code = '''class UltrasonicClient {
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
    const pill = document.getElementById('sensorStatusPill');
    if (!pill) return;
    if (this._connected && this._distanceCm !== null) {
      const m = (this._distanceCm / 100).toFixed(1);
      pill.textContent = `🟢 Sensor · ${m}m`;
      pill.className = 'sensor-pill sensor-online';
    } else {
      pill.textContent = '🔴 Sensor offline · camera est.';
      pill.className = 'sensor-pill sensor-offline';
    }
  }
}
const ultrasonic = new UltrasonicClient('raspberrypi.local', 8765);
ultrasonic.start();
'''
js = js.replace('// ── State ──', '// ── Ultrasonic Client ──\n' + ultrasonic_code + '\n// ── State ──')
js = js.replace('http://10.165.194.112:5000/video', 'http://10.165.194.112:5001/stream')
js = js.replace('http://10.165.194.112:5000', 'http://10.165.194.112:5001')

js = re.sub(r'const (emotion|focus|signLanguage|visualQuality|textScanner).*?;\n', '', js)

detect_loop_start = js.find('function detectLoop(timestamp)')
detect_loop_body = js[detect_loop_start:js.find('// ── UI Updates ──')]
new_loop = '''function detectLoop(timestamp) {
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

  if (neurolensAnalyzer.isLoaded) {
    const obstacleMode = DOM.nlModeSelect ? DOM.nlModeSelect.value : 'navigation';
    neurolensAnalyzer.analyze(DOM.webcam, ctx, DOM.canvas.width, DOM.canvas.height, !usePiCamera, obstacleMode, { ultrasonicCm: ultrasonic.distanceCm })
      .then(result => {
        updateNeuroLensUI(result);
        updateJSON({ status: 'running', neurolens: result });
      });
  }
  animFrameId = requestAnimationFrame(detectLoop);
}
'''
js = js[:detect_loop_start] + new_loop + js[js.find('// ── UI Updates ──'):]

js = re.sub(r'function updateEmotionUI.*?function updateNeuroLensUI', 'function updateNeuroLensUI', js, flags=re.DOTALL)
js = re.sub(r'function updateFocusUI.*?function updateJSON', 'function updateJSON', js, flags=re.DOTALL)
js = re.sub(r'function updateSignUI.*?function updateJSON', 'function updateJSON', js, flags=re.DOTALL)
js = re.sub(r'function updateVisualQualityUI.*?function updateJSON', 'function updateJSON', js, flags=re.DOTALL)
js = re.sub(r'function updateTextScannerUI.*?function updateJSON', 'function updateJSON', js, flags=re.DOTALL)

with open('js/app.js', 'w', encoding='utf-8') as f:
    f.write(js)

# 3. Update neurolens-analyzer.js
with open('js/neurolens-analyzer.js', 'r', encoding='utf-8') as f:
    nljs = f.read()

nljs = nljs.replace("async analyze(video, ctx, canvasWidth, canvasHeight, isMirrored = false, mode = 'navigation') {", "async analyze(video, ctx, canvasWidth, canvasHeight, isMirrored = false, mode = 'navigation', options = {}) {")

fuse_func = '''  _fuseUltrasonicDistance(detections, frameWidth, ultrasonicCm) {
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
'''
nljs = nljs.replace('// ══════════════════════════════════════════════════════════════════════', fuse_func + '\n  // ══════════════════════════════════════════════════════════════════════', 1)

nljs = nljs.replace('const activeDetections = this._trackedObjects.filter(tObj => tObj.isConfirmed);', 'let activeDetections = this._trackedObjects.filter(tObj => tObj.isConfirmed);\n    activeDetections = this._fuseUltrasonicDistance(activeDetections, canvasWidth, options.ultrasonicCm);')

# In the threat card UI update, show the distance source
nljs = nljs.replace("distanceM: (mostDangerous.estimatedCm / 100).toFixed(1),", "distanceM: (mostDangerous.estimatedCm / 100).toFixed(1) + (mostDangerous.distanceSource === 'ultrasonic' ? 'm (sensor)' : 'm (est.)'),")
nljs = nljs.replace("distanceM: (r.estimatedCm / 100).toFixed(1),", "distanceM: (r.estimatedCm / 100).toFixed(1) + (r.distanceSource === 'ultrasonic' ? 'm (sensor)' : 'm (est.)'),")


with open('js/neurolens-analyzer.js', 'w', encoding='utf-8') as f:
    f.write(nljs)

# 4. Append to index.css
css_append = '''
.sensor-pill { display: inline-flex; align-items: center; gap: 4px; font-size: 11px; font-weight: 500; padding: 2px 8px; border-radius: 999px; letter-spacing: 0.01em; transition: background 0.3s, color 0.3s; }
.sensor-online { background: rgba(0, 200, 120, 0.12); color: #00c878; border: 1px solid rgba(0, 200, 120, 0.25); }
.sensor-offline { background: rgba(255, 80, 80, 0.10); color: #ff6060; border: 1px solid rgba(255, 80, 80, 0.20); }
'''
with open('index.css', 'a', encoding='utf-8') as f:
    f.write(css_append)

print("All requested changes applied via python script.")
