# Smart Glasses for the Blind — v2 (Low-Latency Context-Aware Safety Engine)

Real-time obstacle & traffic avoidance system built for **Raspberry Pi Zero 2 W + Camera Module 3 (IMX708) + HC-SR04 Ultrasonic Sensor**, paired with a **GPU-accelerated Python Compute Server** (with automatic CPU fallback) over a phone hotspot and **stereo headphone directional guidance**.

## Architecture Highlights

- **Tier 0 — On-Pi Autonomous Safety Reflex (`pi_node/`, <45 ms, zero Wi-Fi dependency):**
  - 25 Hz edge-timed HC-SR04 reader with closing-velocity calculation (`-d/dt`).
  - Fires instant local `STOP` earcon + voice warning in the wearer's earphones if `<70 cm` or rapid approach is detected — even if the phone hotspot drops.
  - Camera Module 3 configured in **2×2 hardware-binned full-FOV mode** (`2304×1296 → 640×480`) with fast PDAF/hyperfocal focus, HDR, and a 1-slot latest-frame ring buffer over a single binary WebSocket.
- **Tier 1 — High-Speed Multi-Model Compute Server (`server/`, ~15–25 ms on GPU):**
  - **Heavy Detector (`YOLO11m` FP16 on CUDA / `YOLO11s` or `ONNX` CPU fallback):** Full 80-class COCO risk taxonomy with **vehicles, cyclists, traffic lights, stop signs, pedestrians, animals, furniture, and tripping hazards** enabled (1-frame instant confirmation for vehicles).
  - **Sonar-Calibrated Monocular Depth (`Depth Anything V2 Small`, async 10–15 Hz):** Continuously anchors relative depth to the Pi's ultrasonic beam in metric meters — detecting unlabeled **walls, pillars, low overhangs, floor drop-offs/curbs/stairs**, and computing a **5-sector walkable corridor** for accurate *"move left / move right"* guidance.
  - **Home vs. Road Context Engine (`ContextEngine` + `SceneClassifier`):** Automatically switches between `INDOOR_HOME`, `INDOOR_PUBLIC`, `OUTDOOR_WALKWAY`, and `ROAD_TRAFFIC` with **asymmetric fail-safe hysteresis** (instant escalation `<0.25s` to Road mode on traffic; 4s hold before relaxing).
  - **Ego-Motion-Compensated Tracker & Dual Time-to-Collision (`MultiObjectTracker`):** Subtracts wearer head turns via sparse optical flow, detects head-on looming cars via scale & depth TTC, and projects collision cones so parked cars don't spam panic while approaching/crossing cars trigger immediate `CRITICAL` preemption.
  - **3-Tier Stereo Spatial Audio (`AlertScheduler`):** Constant-power Left / Center / Right earphone panning for crisp WAV earcons + interruptible telegraphic voice guidance.
- **Tier 2 — Thin Live HUD Dashboard (`dashboard/`):**
  - Browser-based monitoring HUD (zero ML in browser) with live video, context pill, 5-sector corridor clearances, camera lens switcher (Standard 66° / Wide 102° / Laptop 78°), depth heatmap toggle, simulated sonar slider, and WebAudio stereo headphones support.

## Quick Start

### 1. Laptop Compute Server (Windows — GPU Recommended)

Enable CUDA GPU acceleration + install server dependencies once:
```bat
scripts\setup_gpu.bat
```

Start the server and live dashboard (`http://localhost:8000`):
```bat
scripts\start_server.bat
```

Or run with a recorded street/indoor video clip for safe offline testing:
```bat
tfjs_env\Scripts\python.exe -m server.main --source video --video path\to\road_walk.mp4
```

### 2. Raspberry Pi Zero 2 W (Over Phone Hotspot)

1. Connect both your **Laptop** and **Raspberry Pi Zero 2 W** to your phone's hotspot.
2. Find your laptop's hotspot IP (`ipconfig`, usually `192.168.43.x` or `172.20.10.x`).
3. On the Pi, run the setup script once:
   ```bash
   bash scripts/setup_pi.sh
   ```
4. Start the glasses node (replace IP with your laptop's IP; use `pi_cam3_wide` if you have the Wide lens):
   ```bash
   python3 -m pi_node.glasses_node --server ws://192.168.43.100:8000/ws/pi --camera-profile pi_cam3_standard
   ```

## Camera Module 3 Variants (Standard vs. Wide)

Raspberry Pi Camera Module 3 comes in two lens variants:
- **Standard (`pi_cam3_standard`)**: 66° HFOV (75° diagonal) — smaller flat lens module.
- **Wide (`pi_cam3_wide`)**: 102° HFOV (120° diagonal) — larger rounded fish-eye-style glass lens, and **"Wide"** printed on the PCB.

You can switch between them live in the Dashboard's **Camera Lens** dropdown or via `--camera-profile`, and ultrasonic depth calibration further corrects metric scale automatically.

## Running Safety Tests & Latency Benchmarks

```bat
tfjs_env\Scripts\python.exe -m pytest tests/
tfjs_env\Scripts\python.exe -m tests.benchmark_latency
```
