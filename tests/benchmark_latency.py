"""
End-to-End Pipeline Latency Profiler.
Measures detection, tracking/TTC/context, and total frame latency on the local machine.
"""

from __future__ import annotations

import statistics
import time
import numpy as np

from server.config import ServerConfig
from server.pipeline import NavigationPipeline


def run_benchmark(num_frames: int = 25) -> None:
    cfg = ServerConfig(enable_depth_model=False)
    pipe = NavigationPipeline(cfg, auto_load_depth=False)
    pipe.start()

    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    # Warmup
    for _ in range(3):
        pipe.process_frame(frame, ultrasonic_cm=180.0, render_hud=True)

    det_ms, trk_ms, tot_ms = [], [], []
    for i in range(num_frames):
        out = pipe.process_frame(frame, ultrasonic_cm=180.0 - i * 2.0, render_hud=True)
        det_ms.append(out.metrics["detect_ms"])
        trk_ms.append(out.metrics["track_ms"])
        tot_ms.append(out.metrics["total_ms"])

    pipe.stop()

    print(f"Backend:   {pipe.detector.model_label} ({pipe.detector.backend}, device={pipe.detector.device})")
    print(f"Detect ms: median={statistics.median(det_ms):.1f} ms, p95={sorted(det_ms)[int(0.95*len(det_ms))-1]:.1f} ms")
    print(f"Track ms:  median={statistics.median(trk_ms):.1f} ms")
    print(f"Total ms:  median={statistics.median(tot_ms):.1f} ms (~{1000.0/max(statistics.median(tot_ms), 1e-3):.1f} FPS)")


if __name__ == "__main__":
    run_benchmark()
