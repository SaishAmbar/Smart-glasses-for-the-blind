"""
Smart Glasses v2 — FastAPI & Binary WebSocket Compute Server.

Endpoints:
  - GET  /                     Thin real-time Web HUD Dashboard
  - GET  /api/status           Hardware backend, model, active source & camera profile
  - POST /api/settings         Runtime settings (camera FOV, context override, source, sim sonar)
  - GET  /api/earcons/{name}   Pre-generated crisp WAV earcons
  - WS   /ws/pi                Ultra-low-latency binary frame + sonar link with Raspberry Pi Zero 2 W
  - WS   /ws/dashboard         Live annotated video + telemetry + spatial alert feed for Dashboard
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import struct
import threading
import time
from typing import Any, Dict, Optional, Set

import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel

from server.audio.generate_earcons import ensure_earcons
from server.config import BASE_DIR, CAMERA_PROFILES, EARCONS_DIR, load_config_from_env
from server.pipeline import NavigationPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("smart_glasses.server")


class SettingsUpdate(BaseModel):
    camera_profile: Optional[str] = None
    context_override: Optional[str] = None     # AUTO | INDOOR_HOME | INDOOR_PUBLIC | OUTDOOR_WALKWAY | ROAD_TRAFFIC
    source: Optional[str] = None               # pi | webcam | video
    video_path: Optional[str] = None
    show_depth_overlay: Optional[bool] = None
    overlay_mode: Optional[str] = None         # none | depth | segmentation
    sim_ultrasonic_cm: Optional[float] = None  # Set >0 to simulate ultrasonic in webcam/video mode; <=0 disables


class ServerState:
    """Shared runtime state across WebSocket endpoints and local capture worker."""

    def __init__(self, initial_source: str = "webcam", initial_video: Optional[str] = None):
        self.cfg = load_config_from_env()
        self.pipeline: Optional[NavigationPipeline] = None

        self.active_source: str = initial_source  # "pi" | "webcam" | "video"
        self.video_path: Optional[str] = initial_video
        self.sim_ultrasonic_cm: Optional[float] = None

        self.pi_connected: bool = False
        self.pi_ws: Optional[WebSocket] = None
        self.pi_last_frame_ts: float = 0.0
        self.dashboard_clients: Set[WebSocket] = set()

        # Latest-frame-only slot for Pi binary ingest (prevents TCP/queue lag!)
        self._pi_frame_lock = threading.Lock()
        self._latest_pi_packet: Optional[Tuple[bytes, Dict[str, Any]]] = None
        self._pi_frame_event = threading.Event()

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        ensure_earcons()
        self.pipeline = NavigationPipeline(self.cfg)
        self.pipeline.start()
        if self.active_source == "webcam":
            self.pipeline.set_camera_profile("laptop_webcam")
        self._stop_event.clear()
        self._worker_thread = threading.Thread(target=self._processing_loop, daemon=True, name="inference-loop")
        self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._pi_frame_event.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=2.0)
        if self.pipeline is not None:
            self.pipeline.stop()

    def push_pi_packet(self, jpeg_bytes: bytes, header: Dict[str, Any]) -> None:
        with self._pi_frame_lock:
            self._latest_pi_packet = (jpeg_bytes, header)
            self.pi_last_frame_ts = time.time()
        self._pi_frame_event.set()

    def _processing_loop(self) -> None:
        """Single dedicated inference loop switching seamlessly between Pi, Webcam, and Video Replay."""
        cap: Optional[cv2.VideoCapture] = None
        cap_key: Optional[str] = None

        while not self._stop_event.is_set():
            src = self.active_source

            # ── Mode 1: Raspberry Pi Zero 2 W Stream ──
            if src == "pi":
                if cap is not None:
                    cap.release()
                    cap = None
                    cap_key = None

                triggered = self._pi_frame_event.wait(timeout=0.1)
                if not triggered:
                    continue
                self._pi_frame_event.clear()
                with self._pi_frame_lock:
                    pkt = self._latest_pi_packet
                    self._latest_pi_packet = None
                if pkt is None:
                    continue

                jpeg_bytes, hdr = pkt
                arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    continue

                sonar_cm = hdr.get("ultrasonic_cm")
                closing_mps = float(hdr.get("closing_mps", 0.0) or 0.0)
                capture_ts_ms = hdr.get("ts_ms")
                self._run_and_broadcast(frame, sonar_cm, closing_mps, capture_ts_ms)
                continue

            # ── Mode 2 & 3: Local Laptop Webcam or Video File Replay ──
            desired_key = f"video:{self.video_path}" if (src == "video" and self.video_path) else "webcam:0"
            if cap is None or cap_key != desired_key:
                if cap is not None:
                    cap.release()
                    cap = None
                if src == "video" and self.video_path and Path(self.video_path).exists():
                    cap = cv2.VideoCapture(self.video_path)
                    logger.info("Opened video replay source: %s", self.video_path)
                else:
                    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(0)
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    logger.info("Opened local laptop webcam")
                cap_key = desired_key

            if cap is None or not cap.isOpened():
                time.sleep(0.25)
                continue

            ret, frame = cap.read()
            if not ret or frame is None:
                if src == "video":
                    # Loop video seamlessly for continuous testing
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                else:
                    time.sleep(0.05)
                continue

            # Only burn inference if at least one dashboard or Pi client is listening, or video replay
            if not self.dashboard_clients and not self.pi_connected and src == "webcam":
                time.sleep(0.05)
                continue

            self._run_and_broadcast(
                frame,
                ultrasonic_cm=self.sim_ultrasonic_cm,
                ultrasonic_closing_mps=0.0,
                capture_ts_ms=time.time() * 1000.0,
            )

        if cap is not None:
            cap.release()

    def _run_and_broadcast(
        self,
        frame_bgr: np.ndarray,
        ultrasonic_cm: Optional[float],
        ultrasonic_closing_mps: float,
        capture_ts_ms: Optional[float],
    ) -> None:
        if self.pipeline is None or self._loop is None:
            return
        render_hud = len(self.dashboard_clients) > 0
        output = self.pipeline.process_frame(
            frame_bgr=frame_bgr,
            ultrasonic_cm=ultrasonic_cm,
            ultrasonic_closing_mps=ultrasonic_closing_mps,
            capture_ts_ms=capture_ts_ms,
            render_hud=render_hud,
        )

        # 1. Immediately push spatial alert back to Raspberry Pi Zero 2 W (<5ms)
        if output.alert is not None and self.pi_ws is not None and self.pi_connected:
            alert_payload = json.dumps({"type": "alert", **output.alert.to_dict()})
            asyncio.run_coroutine_threadsafe(self._safe_send_pi(alert_payload), self._loop)

        # 2. Broadcast telemetry + annotated preview JPEG to Web Dashboard clients
        if self.dashboard_clients:
            telemetry = self.pipeline.serialize_telemetry(output)
            telemetry["source"] = self.active_source
            telemetry["pi_connected"] = self.pi_connected
            if output.annotated_bgr is not None:
                ok, enc = cv2.imencode(
                    ".jpg",
                    output.annotated_bgr,
                    [cv2.IMWRITE_JPEG_QUALITY, self.cfg.jpeg_dashboard_quality],
                )
                if ok:
                    telemetry["frame_b64"] = base64.b64encode(enc.tobytes()).decode("ascii")
            payload = json.dumps(telemetry)
            asyncio.run_coroutine_threadsafe(self._broadcast_dashboard(payload), self._loop)

    async def _safe_send_pi(self, text: str) -> None:
        ws = self.pi_ws
        if ws is None:
            return
        try:
            await ws.send_text(text)
        except Exception:
            self.pi_connected = False
            self.pi_ws = None

    async def _broadcast_dashboard(self, text: str) -> None:
        dead = []
        for ws in list(self.dashboard_clients):
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.dashboard_clients.discard(ws)


state = ServerState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    loop = asyncio.get_running_loop()
    state.start(loop)
    yield
    state.stop()


app = FastAPI(title="Smart Glasses v2 — Context-Aware Safety Engine", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DASHBOARD_DIR = BASE_DIR / "dashboard"


@app.get("/")
async def serve_dashboard():
    index = DASHBOARD_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return JSONResponse({"status": "ok", "message": "Smart Glasses v2 API running"})


@app.get("/api/status")
async def get_status():
    p = state.pipeline
    return {
        "status": "running",
        "source": state.active_source,
        "pi_connected": state.pi_connected,
        "camera_profile": state.cfg.camera_profile,
        "available_camera_profiles": {
            k: {"label": v.label, "hfov_deg": v.hfov_deg} for k, v in CAMERA_PROFILES.items()
        },
        "device": p.detector.device if p else "unknown",
        "model": p.detector.model_label if p else "unknown",
        "backend": p.detector.backend if p else "unknown",
        "show_depth_overlay": p.show_depth_overlay if p else False,
        "overlay_mode": p.overlay_mode if p else "none",
        "sim_ultrasonic_cm": state.sim_ultrasonic_cm,
    }


@app.post("/api/settings")
async def update_settings(req: SettingsUpdate):
    p = state.pipeline
    if p is None:
        return JSONResponse({"error": "Pipeline not ready"}, status_code=503)

    if req.camera_profile:
        p.set_camera_profile(req.camera_profile)
    if req.context_override is not None:
        p.set_context_override(req.context_override)
    if req.show_depth_overlay is not None:
        p.show_depth_overlay = req.show_depth_overlay
        p.overlay_mode = "depth" if req.show_depth_overlay else ("none" if p.overlay_mode == "depth" else p.overlay_mode)
    if req.overlay_mode in ("none", "depth", "segmentation"):
        p.overlay_mode = req.overlay_mode
        p.show_depth_overlay = (req.overlay_mode == "depth")
    if req.sim_ultrasonic_cm is not None:
        state.sim_ultrasonic_cm = req.sim_ultrasonic_cm if req.sim_ultrasonic_cm > 0 else None
    if req.source in ("pi", "webcam", "video"):
        state.active_source = req.source
        if req.source == "webcam" and not req.camera_profile:
            p.set_camera_profile("laptop_webcam")
        elif req.source == "pi" and not req.camera_profile and state.cfg.camera_profile == "laptop_webcam":
            p.set_camera_profile("pi_cam3_standard")
    if req.video_path is not None:
        state.video_path = req.video_path

    return await get_status()


@app.get("/api/earcons/{filename}")
async def serve_earcon(filename: str):
    safe_name = Path(filename).name
    target = EARCONS_DIR / safe_name
    if not target.exists():
        return JSONResponse({"error": "Earcon not found"}, status_code=404)
    return FileResponse(str(target), media_type="audio/wav")


@app.websocket("/ws/pi")
async def pi_websocket(websocket: WebSocket):
    """
    Binary ingest from Raspberry Pi Zero 2 W.
    Packet layout: [4-byte big-endian uint32 header_len][UTF-8 JSON header][JPEG bytes]
    """
    await websocket.accept()
    state.pi_ws = websocket
    state.pi_connected = True
    # Automatically switch to Pi camera when glasses connect!
    if state.active_source != "pi":
        state.active_source = "pi"
        if state.pipeline and state.cfg.camera_profile == "laptop_webcam":
            state.pipeline.set_camera_profile("pi_cam3_standard")
    logger.info("Raspberry Pi Zero 2 W connected on /ws/pi")

    try:
        while True:
            msg = await websocket.receive()
            if "bytes" in msg and msg["bytes"]:
                raw = msg["bytes"]
                if len(raw) < 8:
                    continue
                hdr_len = struct.unpack(">I", raw[:4])[0]
                if len(raw) < 4 + hdr_len:
                    continue
                header = json.loads(raw[4 : 4 + hdr_len].decode("utf-8"))
                jpeg_bytes = raw[4 + hdr_len :]
                state.push_pi_packet(jpeg_bytes, header)
            elif "text" in msg and msg["text"]:
                # Optional control / heartbeat JSON from Pi
                data = json.loads(msg["text"])
                if data.get("type") == "hello" and data.get("camera_profile") and state.pipeline:
                    state.pipeline.set_camera_profile(data["camera_profile"])
    except WebSocketDisconnect:
        logger.info("Raspberry Pi Zero 2 W disconnected")
    except Exception as exc:
        logger.warning("Pi WebSocket error: %s", exc)
    finally:
        state.pi_connected = False
        if state.pi_ws is websocket:
            state.pi_ws = None


@app.websocket("/ws/dashboard")
async def dashboard_websocket(websocket: WebSocket):
    await websocket.accept()
    state.dashboard_clients.add(websocket)
    logger.info("Dashboard client connected (%d active)", len(state.dashboard_clients))
    try:
        while True:
            # Accept optional lightweight JSON commands from dashboard
            text = await websocket.receive_text()
            try:
                cmd = json.loads(text)
                if cmd.get("type") == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
            except Exception:
                pass
    except WebSocketDisconnect:
        pass
    finally:
        state.dashboard_clients.discard(websocket)
        logger.info("Dashboard client disconnected (%d active)", len(state.dashboard_clients))


if DASHBOARD_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(DASHBOARD_DIR)), name="static")


def main() -> None:
    parser = argparse.ArgumentParser(description="Smart Glasses v2 Compute Server")
    parser.add_argument("--host", default=state.cfg.host)
    parser.add_argument("--port", type=int, default=state.cfg.port)
    parser.add_argument("--source", choices=["pi", "webcam", "video"], default="webcam")
    parser.add_argument("--video", default=None, help="Path to recorded video clip for safe road/home testing")
    parser.add_argument("--camera-profile", choices=list(CAMERA_PROFILES.keys()), default=None)
    parser.add_argument("--no-depth", action="store_true", help="Disable neural depth model for fastest CPU startup")
    args = parser.parse_args()

    state.active_source = args.source
    state.video_path = args.video
    if args.camera_profile:
        state.cfg.camera_profile = args.camera_profile
    if args.no_depth:
        state.cfg.enable_depth_model = False

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
