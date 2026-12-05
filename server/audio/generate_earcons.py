"""
Procedural Earcon WAV Generator.
Creates crisp, psychoacoustically distinct, zero-latency WAV earcons for:
  - danger_stop.wav      (urgent double high-pitched chirp — ~140ms)
  - vehicle_warn.wav     (distinct pulsing mid-low alert tone — ~180ms)
  - obstacle_near.wav    (soft wooden sonar ping — ~95ms)
  - step_down.wav        (descending two-tone drop cue — ~150ms)
  - context_road.wav     (rising two-note outdoor awareness chime — ~180ms)
  - context_home.wav     (gentle warm chord — ~160ms)

Generated locally as mono 22050Hz 16-bit PCM WAVs so both the Raspberry Pi and the
Web Dashboard can pan them in real time to stereo Left / Center / Right earphones.
"""

from __future__ import annotations

from pathlib import Path
import wave
import numpy as np

from server.config import EARCONS_DIR


SAMPLE_RATE = 22050


def _write_wav(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())


def _tone(freq_hz: float, dur_s: float, amp: float = 0.75, harmonic: float = 0.25) -> np.ndarray:
    n = int(SAMPLE_RATE * dur_s)
    t = np.linspace(0.0, dur_s, n, endpoint=False)
    sig = np.sin(2.0 * np.pi * freq_hz * t) + harmonic * np.sin(4.0 * np.pi * freq_hz * t)
    # Smooth attack/decay envelope to avoid speaker clicks
    fade = max(1, int(SAMPLE_RATE * 0.008))
    env = np.ones(n, dtype=np.float32)
    env[:fade] = np.linspace(0.0, 1.0, fade)
    env[-fade:] = np.linspace(1.0, 0.0, fade)
    return (sig * env * amp).astype(np.float32)


def _sweep(f0: float, f1: float, dur_s: float, amp: float = 0.7) -> np.ndarray:
    n = int(SAMPLE_RATE * dur_s)
    t = np.linspace(0.0, dur_s, n, endpoint=False)
    freqs = np.linspace(f0, f1, n)
    phase = 2.0 * np.pi * np.cumsum(freqs) / SAMPLE_RATE
    sig = np.sin(phase)
    fade = max(1, int(SAMPLE_RATE * 0.010))
    env = np.ones(n, dtype=np.float32)
    env[:fade] = np.linspace(0.0, 1.0, fade)
    env[-fade:] = np.linspace(1.0, 0.0, fade)
    return (sig * env * amp).astype(np.float32)


def _silence(dur_s: float) -> np.ndarray:
    return np.zeros(int(SAMPLE_RATE * dur_s), dtype=np.float32)


def ensure_earcons(target_dir: Path = EARCONS_DIR) -> Path:
    """Generate all earcon WAV files if not already present."""
    target_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        # Urgent double-chirp: unmistakable immediate STOP cue (<150ms)
        "danger_stop.wav": np.concatenate([
            _tone(1280.0, 0.055, amp=0.90, harmonic=0.35),
            _silence(0.028),
            _tone(1560.0, 0.065, amp=0.95, harmonic=0.35),
        ]),
        # Approaching vehicle warning: punchy dual low-mid pulse
        "vehicle_warn.wav": np.concatenate([
            _sweep(420.0, 620.0, 0.080, amp=0.80),
            _silence(0.025),
            _sweep(480.0, 700.0, 0.085, amp=0.85),
        ]),
        # Static obstacle sonar ping: crisp non-jarring woody ping
        "obstacle_near.wav": _tone(680.0, 0.085, amp=0.55, harmonic=0.15),
        # Step-down / curb / stairs: unmistakable descending pitch drop
        "step_down.wav": np.concatenate([
            _tone(820.0, 0.060, amp=0.75, harmonic=0.20),
            _silence(0.015),
            _tone(440.0, 0.085, amp=0.80, harmonic=0.20),
        ]),
        # Context switched to Outdoor / Road
        "context_road.wav": np.concatenate([
            _tone(523.25, 0.070, amp=0.45, harmonic=0.1),
            _silence(0.015),
            _tone(783.99, 0.090, amp=0.50, harmonic=0.1),
        ]),
        # Context switched to Indoor / Home
        "context_home.wav": np.concatenate([
            _tone(587.33, 0.070, amp=0.40, harmonic=0.1),
            _silence(0.015),
            _tone(440.00, 0.090, amp=0.40, harmonic=0.1),
        ]),
    }

    for filename, samples in specs.items():
        out_path = target_dir / filename
        if not out_path.exists():
            _write_wav(out_path, samples)
    return target_dir


if __name__ == "__main__":
    out = ensure_earcons()
    print(f"Generated earcons in {out}")
