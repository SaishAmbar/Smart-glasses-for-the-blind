"""
Spatial Stereo Earphone Audio & Optional Haptics Engine for Raspberry Pi Zero 2 W.

Delivers:
  1. Sub-20ms stereo-panned earcon playback (Left / Center / Right in earphones) using
     constant-power stereo panning and pre-cached mono PCM buffers.
  2. Interruptible telegraphic speech via `espeak-ng` / `espeak` (Priority 0 CRITICAL
     alerts immediately kill any lower-priority speech process!).
  3. Optional GPIO buzzer/coin-vibration motor pulse patterns.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import wave
from typing import Dict, Optional

import numpy as np

from pi_node import config_pi

logger = logging.getLogger("pi_node.audio")

SAMPLE_RATE = 22050


class SpatialAudioHaptics:
    """Handles stereo earcons, preemptive TTS, and optional GPIO haptics on Pi Zero 2 W."""

    def __init__(self, enabled: bool = config_pi.ENABLE_PI_AUDIO):
        self.enabled = enabled
        self._earcons_mono: Dict[str, np.ndarray] = {}
        self._tts_lock = threading.Lock()
        self._tts_proc: Optional[subprocess.Popen] = None
        self._tts_bin = shutil.which("espeak-ng") or shutil.which("espeak")
        self._aplay_bin = shutil.which("aplay")
        self._haptic_pwm = None

        self._build_earcons_in_ram()
        self._init_haptics()

    def _build_earcons_in_ram(self) -> None:
        """Synthesize crisp mono earcon arrays in RAM (~100 KB total, zero disk I/O)."""
        def tone(f: float, d: float, amp: float = 0.75, harm: float = 0.25) -> np.ndarray:
            n = int(SAMPLE_RATE * d)
            t = np.linspace(0.0, d, n, endpoint=False)
            s = np.sin(2.0 * np.pi * f * t) + harm * np.sin(4.0 * np.pi * f * t)
            fade = max(1, int(SAMPLE_RATE * 0.008))
            env = np.ones(n, dtype=np.float32)
            env[:fade] = np.linspace(0.0, 1.0, fade)
            env[-fade:] = np.linspace(1.0, 0.0, fade)
            return (s * env * amp).astype(np.float32)

        def sweep(f0: float, f1: float, d: float, amp: float = 0.75) -> np.ndarray:
            n = int(SAMPLE_RATE * d)
            freqs = np.linspace(f0, f1, n)
            phase = 2.0 * np.pi * np.cumsum(freqs) / SAMPLE_RATE
            s = np.sin(phase)
            fade = max(1, int(SAMPLE_RATE * 0.010))
            env = np.ones(n, dtype=np.float32)
            env[:fade] = np.linspace(0.0, 1.0, fade)
            env[-fade:] = np.linspace(1.0, 0.0, fade)
            return (s * env * amp).astype(np.float32)

        sil = lambda d: np.zeros(int(SAMPLE_RATE * d), dtype=np.float32)

        self._earcons_mono = {
            "danger_stop": np.concatenate([tone(1280, 0.055, 0.90, 0.35), sil(0.025), tone(1560, 0.065, 0.95, 0.35)]),
            "vehicle_warn": np.concatenate([sweep(420, 620, 0.075, 0.80), sil(0.020), sweep(480, 700, 0.080, 0.85)]),
            "obstacle_near": tone(680, 0.085, 0.55, 0.15),
            "step_down": np.concatenate([tone(820, 0.060, 0.75, 0.20), sil(0.015), tone(440, 0.085, 0.80, 0.20)]),
            "context_road": np.concatenate([tone(523.25, 0.070, 0.45, 0.10), sil(0.015), tone(783.99, 0.090, 0.50, 0.10)]),
            "context_home": np.concatenate([tone(587.33, 0.070, 0.40, 0.10), sil(0.015), tone(440.00, 0.090, 0.40, 0.10)]),
        }

    def _init_haptics(self) -> None:
        if config_pi.HAPTIC_GPIO_PIN is None:
            return
        try:
            from gpiozero import PWMOutputDevice

            self._haptic_pwm = PWMOutputDevice(config_pi.HAPTIC_GPIO_PIN)
            logger.info("Haptic/buzzer driver ready on GPIO %d", config_pi.HAPTIC_GPIO_PIN)
        except Exception as exc:
            logger.warning("Could not initialize haptic GPIO %s: %s", config_pi.HAPTIC_GPIO_PIN, exc)

    def dispatch_alert(
        self,
        earcon: str,
        pan: float = 0.0,
        speech: str = "",
        preempt: bool = False,
        haptic_pattern: str = "none",
    ) -> None:
        """Non-blocking dispatch of stereo earcon + optional preemptive TTS + haptics."""
        if haptic_pattern != "none" and self._haptic_pwm is not None:
            threading.Thread(target=self._pulse_haptic, args=(haptic_pattern,), daemon=True).start()

        if not self.enabled:
            return

        if earcon in self._earcons_mono:
            threading.Thread(target=self._play_stereo_earcon, args=(earcon, pan), daemon=True).start()

        if speech:
            threading.Thread(target=self._speak, args=(speech, preempt), daemon=True).start()

    def _play_stereo_earcon(self, earcon_name: str, pan: float) -> None:
        """Apply constant-power stereo panning [-1 left .. +1 right] and play via ALSA aplay."""
        mono = self._earcons_mono.get(earcon_name)
        if mono is None or not self._aplay_bin:
            return
        pan_c = max(-1.0, min(1.0, float(pan)))
        angle = (pan_c + 1.0) * (math.pi / 4.0)  # 0 (full left) -> pi/2 (full right)
        gain_l = math.cos(angle)
        gain_r = math.sin(angle)

        stereo = np.stack([mono * gain_l, mono * gain_r], axis=1)
        pcm = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype(np.int16)

        try:
            proc = subprocess.Popen(
                [self._aplay_bin, "-q", "-t", "raw", "-f", "S16_LE", "-c", "2", "-r", str(SAMPLE_RATE)],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            proc.communicate(input=pcm.tobytes(), timeout=1.0)
        except Exception as exc:
            logger.debug("aplay stereo earcon error: %s", exc)

    def _speak(self, text: str, preempt: bool) -> None:
        if not self._tts_bin:
            return
        with self._tts_lock:
            if self._tts_proc is not None and self._tts_proc.poll() is None:
                if not preempt:
                    return
                # Preempt lower-priority speech immediately for CRITICAL threats!
                try:
                    self._tts_proc.kill()
                except Exception:
                    pass
            try:
                self._tts_proc = subprocess.Popen(
                    [self._tts_bin, "-s", str(config_pi.TTS_SPEED_WPM), "-a", "180", text],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception as exc:
                logger.debug("TTS error: %s", exc)

    def _pulse_haptic(self, pattern: str) -> None:
        if self._haptic_pwm is None:
            return
        try:
            if pattern == "urgent_double":
                for _ in range(2):
                    self._haptic_pwm.value = 1.0
                    threading.Event().wait(0.09)
                    self._haptic_pwm.value = 0.0
                    threading.Event().wait(0.06)
            elif pattern == "pulse":
                self._haptic_pwm.value = 0.75
                threading.Event().wait(0.11)
                self._haptic_pwm.value = 0.0
            else:
                self._haptic_pwm.value = 0.40
                threading.Event().wait(0.06)
                self._haptic_pwm.value = 0.0
        except Exception:
            pass
