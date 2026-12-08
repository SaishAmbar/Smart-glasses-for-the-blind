# Smart Glasses for the Blind — v2 (Low-Latency Context-Aware Safety Engine)

Real-time obstacle, footpath, and traffic avoidance system built for **Raspberry Pi Zero 2 W + Camera Module 3 (IMX708) + HC-SR04 Ultrasonic Sensor**, paired with a **3-model GPU-accelerated Python Compute Server** (with automatic CPU fallback) over a phone hotspot and **stereo headphone directional guidance**.

## Architecture Highlights

- **Tier 0 — On-Pi Autonomous Safety Reflex (`pi_node/`, <45 ms, zero Wi-Fi dependency):**
  - 25 Hz HC-SR04 ultrasonic reader with closing-velocity calculation (`-d/dt`).
  - Fires instant local `STOP` warning if `<70 cm` or rapid approach is detected — even if the phone hotspot drops.
  - Camera Module 3 configured in **2×2 hardware-binned full-FOV mode** (`2304×1296 → 640×480`) with fast PDAF/hyperfocal focus, HDR, and a 1-slot latest-frame ring buffer over a single binary WebSocket (`/ws/pi`).
- **Tier 1 — 3-Model GPU Compute Server (`server/`, ~38 ms critical path on RTX 5060):**
  - **Heavy Object Detector (`YOLO11m` FP16 on CUDA / `YOLO11s` or `ONNX` CPU fallback):** Full 80-class COCO risk taxonomy with **vehicles (`car`, `bus`, `truck`, `motorcycle`, `bicycle`), `traffic light` (Red/Yellow/Green), `stop sign`, `person`, animals, furniture, and tripping hazards** enabled (1-frame instant confirmation for vehicles).
  - **Pixel-Level Semantic Segmenter (`SegFormer-B0 ADE20K`, async 8 Hz, `21.1 ms` on CUDA):** Labels 150 indoor/outdoor classes to detect **the surface under the wearer's feet** (`FOOTPATH`, `ROAD`, `INDOOR_FLOOR`, `STAIRS`, `WATER`), warns on **footpath-to-road drift** (*"Road edge on right, keep left on footpath"*), guides back to the footpath if on a road, and emits named alerts for **`stairs`**, **`pole`**, **`wall`**, **`door`**, **`fence`**, **`water hazard`**, **`tree`**, **`cabinet`**, **`counter`**, **`bin`**, **`box`**, and **`signboard`**.
  - **Sonar-Calibrated Monocular Depth (`Depth Anything V2 Small`, async 12 Hz):** Continuously anchors relative depth to the Pi's ultrasonic beam in metric meters — detecting unlabeled **walls, pillars, low overhangs, floor drop-offs/curbs/stairs**, and computing a **5-sector walkable corridor** for accurate *"move left / move right"* guidance.
  - **Home vs. Road Context Engine (`ContextEngine`):** Automatically switches between `INDOOR_HOME`, `INDOOR_PUBLIC`, `OUTDOOR_WALKWAY`, and `ROAD_TRAFFIC` with **asymmetric fail-safe hysteresis** (instant escalation `<0.25s` to Road mode on traffic/road surface; 4s hold before relaxing).
  - **Ego-Motion-Compensated Tracker & Dual Time-to-Collision (`MultiObjectTracker`):** Subtracts wearer head turns via sparse optical flow, detects head-on looming cars via scale & depth TTC, and projects collision cones so parked cars don't spam panic while approaching/crossing cars trigger immediate `CRITICAL` preemption.
  - **3-Tier Stereo Spatial Audio (`AlertScheduler`):** Constant-power Left / Center / Right earphone panning for crisp WAV earcons + interruptible telegraphic voice guidance.
- **Tier 2 — Thin Live HUD Dashboard (`dashboard/`):**
  - Browser-based monitoring HUD (zero ML in browser) on port `8000` with live video, **Environment Mode** & **Surface Under Feet** pills, **AI Visual Overlay** switcher (`None` / `Footpath / Road / Structure Map` / `Depth Heatmap`), 5-sector corridor clearances, camera lens switcher, simulated sonar slider, and WebAudio stereo headphones support.

## Hardware Wiring (Raspberry Pi Zero 2 W)

### Camera Module 3
- Plug the CSI ribbon cable into the Pi Zero 2 W camera connector (contacts facing down).
- **Camera Module 3 Variants:**
  - **Standard (`pi_cam3_standard` — default, e.g., `TNBA1392`):** 66° HFOV (75°–76° diagonal), smaller flat lens module.
  - **Wide (`pi_cam3_wide`):** 102° HFOV (120° diagonal), larger rounded glass lens with *"Wide"* printed on the PCB.

### HC-SR04 Ultrasonic Sensor (`TRIG=GPIO 23`, `ECHO=GPIO 24`)
Hold the Pi Zero 2 W flat with the 40-pin header along the **top edge** (Pin 2 = top-left corner, counting even pins left → right along the outer row):

| HC-SR04 Pin | Pi Connection | Physical Pin | Notes |
| :--- | :--- | :--- | :--- |
| **`VCC`** | **5V** | **Pin 2** | 1st pin from left (outer row) |
| **`GND`** | **GND** | **Pin 6** | 3rd pin from left (outer row) |
| **`TRIG`** | **GPIO 23** | **Pin 16** | 8th pin from left (outer row) |
| **`ECHO`** | **GPIO 24** *(via divider)* | **Pin 18** | 9th pin from left (outer row) |

> **Important (3.3V GPIO Protection):** HC-SR04 `ECHO` outputs 5V. Wire a resistor divider before Pin 18:
> `ECHO ──[ 1 kΩ ]──┬──▶ Pin 18 (GPIO 24)` and `Pin 18 ──[ 2 kΩ ]── GND (Pin 14/6)` *(two `1 kΩ` in series also works for `2 kΩ`)*.

## Quick Start

### 1. Laptop Compute Server (Windows — CUDA GPU Recommended)

Enable CUDA 12.8 PyTorch + install server dependencies once:
```bat
scripts\setup_gpu.bat
```

Start the v2 GPU server and live dashboard (`http://localhost:8000`):
```bat
scripts\start_server.bat
```

Allow incoming Pi connections on port `8000` (run once in Admin PowerShell if Windows Firewall blocks the Pi):
```powershell
New-NetFirewallRule -DisplayName "SmartGlasses8000" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow
```

Or run with a recorded street/indoor video clip for safe offline testing:
```bat
tfjs_env\Scripts\python.exe -m server.main --source video --video path\to\road_walk.mp4
```

### 2. Raspberry Pi Zero 2 W (Over 2.4 GHz Phone Hotspot)

1. Connect both your **Laptop** and **Raspberry Pi Zero 2 W** to your phone's **2.4 GHz** hotspot.
2. Find your laptop's hotspot IP (`ipconfig` → Wireless LAN adapter Wi-Fi → IPv4 Address).
3. On the Pi, install the system packages once:
   ```bash
   sudo apt-get update && sudo apt-get install -y python3-picamera2 python3-opencv python3-numpy python3-gpiozero python3-lgpio python3-websockets espeak-ng alsa-utils
   ```
4. Copy `pi_node/` to the Pi (`scp -r pi_node pi@pi.local:~/`) and run:
   ```bash
   python3 -m pi_node.glasses_node --server ws://<LAPTOP_IP>:8000/ws/pi --camera-profile pi_cam3_standard
   ```
   *(Use `--no-rotate` if your camera is mounted landscape, or `--camera-profile pi_cam3_wide` if using the Wide lens.)*

## Running Safety Tests & Latency Benchmarks

```bat
tfjs_env\Scripts\python.exe -m pytest tests/ -v
tfjs_env\Scripts\python.exe -m tests.benchmark_latency
```

Verified results on **NVIDIA GeForce RTX 5060 Laptop GPU**:
- **Safety Unit Tests (`pytest tests/`):** 16 / 16 passing
- **YOLO11m CUDA FP16:** `36.3 ms` median (`~26.2 FPS` end-to-end with tracking/TTC/context)
- **SegFormer-B0 ADE20K CUDA FP16 (async):** `21.1 ms` median (`0 ms` added to detector critical path)
