/**
 * Smart Glasses v2 — Thin Real-Time HUD + WebAudio Stereo Earphone Engine.
 * Zero heavy ML runs in the browser; all inference executes on the Python GPU/CPU server.
 */

const $ = (id) => document.getElementById(id);

const DOM = {
  connDot: $('connDot'),
  backendMeta: $('backendMeta'),
  contextPill: $('contextPill'),
  surfacePill: $('surfacePill'),
  piPill: $('piPill'),
  sonarPill: $('sonarPill'),
  liveFrame: $('liveFrame'),
  waitingBanner: $('waitingBanner'),
  fpsChip: $('fpsChip'),
  detectChip: $('detectChip'),
  totalChip: $('totalChip'),
  e2eChip: $('e2eChip'),
  corridorRec: $('corridorRec'),
  sectorGrid: $('sectorGrid'),
  zoneBadge: $('zoneBadge'),
  guidanceBanner: $('guidanceBanner'),
  threatDetails: $('threatDetails'),
  tObject: $('tObject'),
  tDistance: $('tDistance'),
  tTtc: $('tTtc'),
  tDir: $('tDir'),
  threatCount: $('threatCount'),
  threatList: $('threatList'),
  btnWebcam: $('btnWebcam'),
  btnPi: $('btnPi'),
  selCamera: $('selCamera'),
  selContext: $('selContext'),
  chkAudio: $('chkAudio'),
  selOverlay: $('selOverlay'),
  rngSonar: $('rngSonar'),
  simSonarVal: $('simSonarVal'),
};

// ── Spatial WebAudio Stereo Engine (Left / Center / Right Headphones) ──
class SpatialHeadphoneAudio {
  constructor() {
    this.ctx = null;
    this.buffers = new Map();
    this.enabled = true;
    this.unlocked = false;
  }

  async unlock() {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AudioCtx();
    }
    if (this.ctx.state === 'suspended') {
      await this.ctx.resume();
    }
    if (!this.unlocked) {
      this.unlocked = true;
      await this._preloadEarcons();
    }
  }

  async _preloadEarcons() {
    const names = [
      'danger_stop',
      'vehicle_warn',
      'obstacle_near',
      'step_down',
      'context_road',
      'context_home',
    ];
    for (const name of names) {
      try {
        const res = await fetch(`/api/earcons/${name}.wav`);
        if (!res.ok) continue;
        const arr = await res.arrayBuffer();
        const decoded = await this.ctx.decodeAudioData(arr);
        this.buffers.set(name, decoded);
      } catch (_) {}
    }
  }

  playAlert(alert) {
    if (!this.enabled || !alert) return;

    // 1. Instant stereo-panned earcon (<15ms)
    if (this.ctx && this.ctx.state === 'running' && this.buffers.has(alert.earcon)) {
      const src = this.ctx.createBufferSource();
      src.buffer = this.buffers.get(alert.earcon);

      const panner = this.ctx.createStereoPanner();
      panner.pan.value = Math.max(-1, Math.min(1, Number(alert.pan || 0)));

      const gain = this.ctx.createGain();
      gain.gain.value = alert.priority === 0 ? 1.0 : 0.78;

      src.connect(panner);
      panner.connect(gain);
      gain.connect(this.ctx.destination);
      src.start();
    }

    // 2. Preemptive telegraphic voice guidance
    if (alert.speech && 'speechSynthesis' in window) {
      if (alert.preempt) {
        window.speechSynthesis.cancel();
      } else if (window.speechSynthesis.speaking) {
        return;
      }
      const utter = new SpeechSynthesisUtterance(alert.speech);
      utter.rate = alert.priority === 0 ? 1.25 : 1.1;
      utter.pitch = alert.priority === 0 ? 1.18 : 1.0;
      utter.volume = 1.0;
      window.speechSynthesis.speak(utter);
    }
  }
}

const spatialAudio = new SpatialHeadphoneAudio();

// Unlock WebAudio on first click/keydown (browser autoplay policy)
window.addEventListener('pointerdown', () => spatialAudio.unlock(), { once: true });
window.addEventListener('keydown', () => spatialAudio.unlock(), { once: true });

// ── Server Settings API ──
async function postSettings(patch) {
  try {
    const res = await fetch('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    });
    if (res.ok) {
      const status = await res.json();
      syncControlsFromStatus(status);
    }
  } catch (err) {
    console.error('Settings update failed:', err);
  }
}

function syncControlsFromStatus(st) {
  if (!st) return;
  DOM.backendMeta.textContent = `${st.model} · ${st.backend} (${(st.device || 'cpu').toUpperCase()})`;
  DOM.selCamera.value = st.camera_profile || 'laptop_webcam';
  if (DOM.selOverlay) DOM.selOverlay.value = st.overlay_mode || 'none';
  DOM.btnWebcam.classList.toggle('active', st.source === 'webcam');
  DOM.btnPi.classList.toggle('active', st.source === 'pi');
}

// ── UI Event Listeners ──
DOM.btnWebcam.addEventListener('click', () => {
  spatialAudio.unlock();
  postSettings({ source: 'webcam', camera_profile: 'laptop_webcam' });
});
DOM.btnPi.addEventListener('click', () => {
  spatialAudio.unlock();
  postSettings({ source: 'pi', camera_profile: DOM.selCamera.value === 'laptop_webcam' ? 'pi_cam3_standard' : DOM.selCamera.value });
});
DOM.selCamera.addEventListener('change', (e) => postSettings({ camera_profile: e.target.value }));
DOM.selContext.addEventListener('change', (e) => postSettings({ context_override: e.target.value }));
DOM.selOverlay.addEventListener('change', (e) => postSettings({ overlay_mode: e.target.value }));
DOM.chkAudio.addEventListener('change', (e) => {
  spatialAudio.enabled = e.target.checked;
  if (e.target.checked) spatialAudio.unlock();
  else if ('speechSynthesis' in window) window.speechSynthesis.cancel();
});
DOM.rngSonar.addEventListener('input', (e) => {
  const val = Number(e.target.value);
  DOM.simSonarVal.textContent = val > 0 ? `${val} cm` : 'Off';
  postSettings({ sim_ultrasonic_cm: val });
});

// ── Live Telemetry WebSocket ──
function connectDashboardWs() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${proto}//${location.host}/ws/dashboard`);

  ws.onopen = async () => {
    DOM.connDot.classList.add('online');
    try {
      const st = await (await fetch('/api/status')).json();
      syncControlsFromStatus(st);
    } catch (_) {}
  };

  ws.onmessage = (event) => {
    const data = JSON.parse(event.data);
    if (data.type !== 'telemetry') return;
    renderTelemetry(data);
  };

  ws.onclose = () => {
    DOM.connDot.classList.remove('online');
    setTimeout(connectDashboardWs, 1500);
  };
  ws.onerror = () => ws.close();
}

function renderTelemetry(data) {
  // 1. Live annotated JPEG frame
  if (data.frame_b64) {
    DOM.liveFrame.src = `data:image/jpeg;base64,${data.frame_b64}`;
    DOM.liveFrame.style.display = 'block';
    DOM.waitingBanner.style.display = 'none';
  }

  // 2. Metrics & hardware status
  const m = data.metrics || {};
  DOM.fpsChip.textContent = `${m.fps ?? 0} FPS`;
  DOM.detectChip.textContent = `DET ${m.detect_ms ?? '--'} ms`;
  DOM.totalChip.textContent = `TOT ${m.total_ms ?? '--'} ms`;
  DOM.e2eChip.textContent = m.e2e_ms != null ? `E2E ${m.e2e_ms} ms` : 'E2E LOCAL';
  DOM.backendMeta.textContent = `${m.model || '?'} · ${m.backend || '?'} · ${m.resolution || ''} · HFOV ${m.camera_hfov || '?'}°`;

  // 3. Pi & Sonar pills
  DOM.piPill.textContent = data.pi_connected ? 'Pi Online' : 'Pi Offline';
  DOM.piPill.className = `pill sensor-pill ${data.pi_connected ? 'online' : 'offline'}`;

  if (data.ultrasonic_cm != null) {
    DOM.sonarPill.textContent = `Sonar ${(data.ultrasonic_cm / 100).toFixed(2)}m`;
    DOM.sonarPill.className = 'pill sensor-pill online';
  } else {
    DOM.sonarPill.textContent = m.depth_neural ? 'Depth AI Est.' : 'Camera Est.';
    DOM.sonarPill.className = 'pill sensor-pill offline';
  }

  // 4. Environment Context Pill
  const ctx = data.context || {};
  DOM.contextPill.textContent = (ctx.label || 'HOME').toUpperCase();
  const ctxClassMap = {
    INDOOR_HOME: 'ctx-home',
    INDOOR_PUBLIC: 'ctx-public',
    OUTDOOR_WALKWAY: 'ctx-walkway',
    ROAD_TRAFFIC: 'ctx-road',
  };
  DOM.contextPill.className = `pill context-pill ${ctxClassMap[ctx.mode] || 'ctx-home'}`;

  // Surface Under Feet Pill (from SegFormer ADE20K)
  if (DOM.surfacePill) {
    const surf = ctx.surface_under_feet || 'UNKNOWN';
    if (surf === 'ROAD') {
      DOM.surfacePill.textContent = ctx.footpath_side ? `ON ROAD (Path ${ctx.footpath_side})` : 'SURFACE: ON ROAD';
      DOM.surfacePill.className = 'pill context-pill ctx-road';
    } else if (surf === 'FOOTPATH') {
      DOM.surfacePill.textContent = ctx.road_adjacent_side ? `FOOTPATH (Road ${ctx.road_adjacent_side})` : 'SURFACE: FOOTPATH';
      DOM.surfacePill.className = 'pill context-pill ctx-walkway';
    } else if (surf === 'INDOOR_FLOOR') {
      DOM.surfacePill.textContent = 'SURFACE: INDOOR FLOOR';
      DOM.surfacePill.className = 'pill context-pill ctx-home';
    } else if (surf === 'STAIRS') {
      DOM.surfacePill.textContent = 'SURFACE: STAIRS';
      DOM.surfacePill.className = 'pill context-pill ctx-road';
    } else {
      DOM.surfacePill.textContent = m.seg_ready ? 'Surface: Scanning' : 'SegFormer Loading';
      DOM.surfacePill.className = 'pill sensor-pill offline';
    }
  }

  // 5. 5-Sector Walkable Corridor Clearances
  DOM.corridorRec.textContent = `RECOMMENDED: ${data.recommended_corridor || 'CENTER'}`;
  const sectors = data.sector_clearances_m || [];
  DOM.sectorGrid.querySelectorAll('.sector').forEach((el, idx) => {
    const d = sectors[idx];
    const strong = el.querySelector('strong');
    strong.textContent = d != null ? `${d.toFixed(1)}m` : '--';
    el.classList.remove('sec-crit', 'sec-warn', 'sec-safe');
    if (d != null) {
      el.classList.add(d < 0.9 ? 'sec-crit' : (d < 1.8 ? 'sec-warn' : 'sec-safe'));
    }
  });

  // 6. Primary Threat & Guidance Card
  const zone = (data.alert_zone || 'SAFE').toLowerCase();
  DOM.zoneBadge.textContent = data.alert_zone || 'SAFE';
  DOM.zoneBadge.className = `zone-badge ${zone}`;

  const pt = data.primary_threat;
  if (pt) {
    DOM.guidanceBanner.textContent = pt.guidance || `${pt.class.toUpperCase()} ${pt.direction}`;
    DOM.guidanceBanner.className = `guidance-banner ${zone}`;
    DOM.threatDetails.classList.remove('hidden');
    DOM.tObject.textContent = pt.class;
    DOM.tDistance.textContent = `${pt.distance_m.toFixed(1)}m (${pt.distance_source === 'ultrasonic' ? 'sonar' : 'est'})`;
    DOM.tTtc.textContent = pt.ttc_s != null ? `${pt.ttc_s.toFixed(1)}s` : (pt.is_moving ? 'MOVING' : 'STATIC');
    DOM.tDir.textContent = pt.direction;
  } else {
    DOM.guidanceBanner.textContent = 'Path clear — walk straight';
    DOM.guidanceBanner.className = 'guidance-banner safe';
    DOM.threatDetails.classList.add('hidden');
  }

  // 7. Active Threats List
  const list = data.threats || [];
  DOM.threatCount.textContent = String(list.length);
  if (list.length === 0) {
    DOM.threatList.innerHTML = '<div class="empty-msg">No hazards in active safety zone</div>';
  } else {
    DOM.threatList.innerHTML = list
      .map((t) => {
        const tag = t.ttc_s != null ? `TTC ${t.ttc_s.toFixed(1)}s` : (t.is_moving ? 'MOV' : t.direction);
        return `
          <div class="threat-row z-${t.zone.toLowerCase()}">
            <strong>${t.class.toUpperCase()}</strong>
            <span class="mono">${t.distance_m.toFixed(1)}m</span>
            <span class="mono">${tag}</span>
          </div>
        `;
      })
      .join('');
  }

  // 8. Trigger Spatial Headphone Alert if scheduled on this frame
  if (data.alert) {
    spatialAudio.playAlert(data.alert);
  }
}

connectDashboardWs();
