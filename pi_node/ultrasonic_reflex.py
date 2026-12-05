"""
Autonomous HC-SR04 Ultrasonic Sensor & Sub-45ms Offline Safety Reflex.

Runs on Raspberry Pi Zero 2 W at 25 Hz:
  - Uses gpiozero / lgpio / RPi.GPIO (graceful simulation mode off-Pi).
  - Applies 3-sample median + spike rejection + closing velocity calculation (-d/dt).
  - Immediately triggers local emergency reflex callback if distance < 70cm OR rapid
    closing speed is detected, EVEN WHEN Wi-Fi / server connection is offline!
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import threading
import time
from typing import Callable, Deque, Optional

from pi_node import config_pi

logger = logging.getLogger("pi_node.ultrasonic")


@dataclass
class SonarReading:
    """Thread-safe snapshot of latest filtered ultrasonic measurement."""

    distance_cm: Optional[float] = None
    closing_mps: float = 0.0
    valid: bool = False
    timestamp: float = 0.0


class UltrasonicReflexSensor:
    """25 Hz ultrasonic reader with built-in autonomous offline collision reflex."""

    def __init__(
        self,
        trig_pin: int = config_pi.TRIG_PIN,
        echo_pin: int = config_pi.ECHO_PIN,
        poll_hz: float = config_pi.ULTRASONIC_HZ,
        on_local_reflex: Optional[Callable[[SonarReading], None]] = None,
    ):
        self.trig_pin = trig_pin
        self.echo_pin = echo_pin
        self.poll_hz = poll_hz
        self.on_local_reflex = on_local_reflex

        self._lock = threading.Lock()
        self._reading = SonarReading()
        self._raw_window: Deque[float] = deque(maxlen=3)
        self._prev_dist_m: Optional[float] = None
        self._prev_ts: Optional[float] = None
        self._last_reflex_ts: float = 0.0

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._backend = "sim"
        self._gz_sensor = None
        self._gpio = None
        self._init_hardware()

    def _init_hardware(self) -> None:
        # Prefer gpiozero (uses lgpio/pigpio edge timestamps on modern Pi OS -> low CPU, less jitter)
        try:
            from gpiozero import DistanceSensor

            self._gz_sensor = DistanceSensor(
                echo=self.echo_pin,
                trigger=self.trig_pin,
                max_distance=config_pi.ULTRASONIC_MAX_CM / 100.0,
                queue_len=1,
            )
            self._backend = "gpiozero"
            logger.info("HC-SR04 initialized via gpiozero (TRIG=%d, ECHO=%d)", self.trig_pin, self.echo_pin)
            return
        except Exception:
            pass

        # Fallback to RPi.GPIO
        try:
            import RPi.GPIO as GPIO

            GPIO.setwarnings(False)
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(self.trig_pin, GPIO.OUT)
            GPIO.setup(self.echo_pin, GPIO.IN)
            GPIO.output(self.trig_pin, False)
            self._gpio = GPIO
            self._backend = "rpi_gpio"
            logger.info("HC-SR04 initialized via RPi.GPIO (TRIG=%d, ECHO=%d)", self.trig_pin, self.echo_pin)
            return
        except Exception:
            pass

        self._backend = "sim"
        logger.warning("GPIO unavailable — running HC-SR04 in simulation mode (returns None/offline)")

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="sonar-reflex")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._gz_sensor is not None:
            try:
                self._gz_sensor.close()
            except Exception:
                pass
        if self._gpio is not None:
            try:
                self._gpio.cleanup([self.trig_pin, self.echo_pin])
            except Exception:
                pass

    def get_reading(self) -> SonarReading:
        with self._lock:
            return self._reading

    def _read_raw_cm(self) -> Optional[float]:
        if self._backend == "gpiozero" and self._gz_sensor is not None:
            dist_m = self._gz_sensor.distance
            if dist_m is None:
                return None
            cm = dist_m * 100.0
            return cm if 2.0 <= cm <= config_pi.ULTRASONIC_MAX_CM else None

        if self._backend == "rpi_gpio" and self._gpio is not None:
            GPIO = self._gpio
            GPIO.output(self.trig_pin, False)
            time.sleep(0.0005)
            GPIO.output(self.trig_pin, True)
            time.sleep(0.00001)
            GPIO.output(self.trig_pin, False)

            t_wait = time.perf_counter()
            deadline = t_wait + 0.028
            while GPIO.input(self.echo_pin) == 0:
                t_wait = time.perf_counter()
                if t_wait > deadline:
                    return None

            pulse_start = t_wait
            deadline = pulse_start + 0.025
            while GPIO.input(self.echo_pin) == 1:
                now_p = time.perf_counter()
                if now_p > deadline:
                    return None
            pulse_end = time.perf_counter()

            cm = (pulse_end - pulse_start) * 17150.0
            return cm if 2.0 <= cm <= config_pi.ULTRASONIC_MAX_CM else None

        return None

    def _loop(self) -> None:
        period = 1.0 / max(self.poll_hz, 5.0)
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            now = time.time()
            raw_cm = self._read_raw_cm()

            if raw_cm is not None:
                self._raw_window.append(raw_cm)
                sorted_w = sorted(self._raw_window)
                med_cm = sorted_w[len(sorted_w) // 2]
                dist_m = med_cm / 100.0

                closing_mps = 0.0
                if self._prev_dist_m is not None and self._prev_ts is not None:
                    dt = max(now - self._prev_ts, 0.015)
                    if dt < 0.35:
                        raw_v = (self._prev_dist_m - dist_m) / dt
                        # Reject physically impossible sonar glitches (> 15 m/s)
                        if abs(raw_v) <= 15.0:
                            closing_mps = max(0.0, raw_v)

                self._prev_dist_m = dist_m
                self._prev_ts = now

                snap = SonarReading(
                    distance_cm=round(med_cm, 1),
                    closing_mps=round(closing_mps, 2),
                    valid=True,
                    timestamp=now,
                )
                with self._lock:
                    self._reading = snap

                # Autonomous Local Reflex Check (<45ms, works even if Wi-Fi is completely dead!)
                is_critical = med_cm <= config_pi.REFLEX_CRITICAL_CM
                is_fast_approach = (
                    med_cm <= config_pi.REFLEX_CLOSING_DIST_CM
                    and closing_mps >= config_pi.REFLEX_CLOSING_MPS
                )
                if (is_critical or is_fast_approach) and self.on_local_reflex is not None:
                    if (now - self._last_reflex_ts) >= config_pi.REFLEX_COOLDOWN_S:
                        self._last_reflex_ts = now
                        try:
                            self.on_local_reflex(snap)
                        except Exception as exc:
                            logger.debug("Reflex callback error: %s", exc)
            else:
                with self._lock:
                    self._reading = SonarReading(distance_cm=None, closing_mps=0.0, valid=False, timestamp=now)

            sleep_s = period - (time.perf_counter() - t0)
            if sleep_s > 0.002:
                self._stop_event.wait(sleep_s)
