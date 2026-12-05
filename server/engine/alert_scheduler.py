"""
Preemptive 3-Tier Spatial Alert Scheduler.

Decides WHEN to emit an earcon + directional voice instruction to the wearer's earphones:
  - Priority 0 (CRITICAL): Preempts anything currently speaking; short 0.85s cooldown.
  - Priority 1 (WARNING):  2.4s cooldown per threat_id, overridden immediately if threat
                           escalates in priority or distance shrinks sharply.
  - Priority 2 (INFO):     6.0s cooldown (context changes, red traffic lights).

Produces compact JSON commands consumed by BOTH:
  - Raspberry Pi Zero 2 W (`pi_node/audio_haptics.py` -> earphones/headphones + optional haptic)
  - Web Dashboard (`dashboard/dashboard.js` -> WebAudio stereo panning + SpeechSynthesis)
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import time
from typing import Dict, Optional

from server.config import AlertPriority, EnvironmentContext
from server.engine.threat_engine import FrameAssessment


@dataclass
class AlertCommand:
    """Compact spatial alert command sent to Pi / Dashboard earphones."""

    priority: int                  # 0=CRITICAL, 1=WARNING, 2=INFO
    preempt: bool                  # True -> cancel ongoing lower-priority speech immediately
    earcon: str                    # danger_stop | vehicle_warn | obstacle_near | step_down | context_road | context_home
    pan: float                     # -1.0 (full left ear) .. 0.0 (center) .. +1.0 (full right ear)
    speech: str                    # Short telegraphic voice guidance
    haptic_pattern: str            # "urgent_double" | "pulse" | "soft" | "none"
    threat_id: str
    distance_m: Optional[float]
    ttc_s: Optional[float]
    timestamp: float

    def to_dict(self) -> dict:
        return asdict(self)


class AlertScheduler:
    """Manages cooldowns, preemption, and escalation overrides across threat streams."""

    def __init__(self):
        self._last_fired_by_id: Dict[str, float] = {}
        self._last_priority_by_id: Dict[str, AlertPriority] = {}
        self._last_global_alert_ts: float = 0.0
        self._last_global_priority: AlertPriority = AlertPriority.NONE
        self._last_context_announce_ts: float = 0.0

    def schedule(
        self,
        assessment: FrameAssessment,
        now: Optional[float] = None,
    ) -> Optional[AlertCommand]:
        """Return an AlertCommand if an alert should fire right now, else None."""
        ts = now if now is not None else time.time()

        # 1. Evaluate primary threat first (always takes precedence over context announcements)
        threat = assessment.primary_threat
        if threat is not None and threat.priority != AlertPriority.NONE:
            cooldown = {
                AlertPriority.CRITICAL: 0.85,
                AlertPriority.WARNING: 2.40,
                AlertPriority.INFO: 5.50,
            }.get(threat.priority, 3.0)

            last_ts = self._last_fired_by_id.get(threat.threat_id, 0.0)
            prev_prio = self._last_priority_by_id.get(threat.threat_id, AlertPriority.NONE)
            escalated = int(threat.priority) < int(prev_prio)

            # Global anti-spam guard (CRITICAL can interrupt after 0.35s; WARNING after 0.9s)
            min_global_gap = 0.35 if threat.priority == AlertPriority.CRITICAL else 0.95
            higher_than_ongoing = int(threat.priority) < int(self._last_global_priority)

            can_fire_id = escalated or ((ts - last_ts) >= cooldown)
            can_fire_global = higher_than_ongoing or ((ts - self._last_global_alert_ts) >= min_global_gap)

            if can_fire_id and can_fire_global:
                self._last_fired_by_id[threat.threat_id] = ts
                self._last_priority_by_id[threat.threat_id] = threat.priority
                self._last_global_alert_ts = ts
                self._last_global_priority = threat.priority
                self._prune_old(ts)

                haptic = (
                    "urgent_double"
                    if threat.priority == AlertPriority.CRITICAL
                    else ("pulse" if threat.priority == AlertPriority.WARNING else "soft")
                )
                return AlertCommand(
                    priority=int(threat.priority),
                    preempt=(threat.priority == AlertPriority.CRITICAL or higher_than_ongoing),
                    earcon=threat.earcon,
                    pan=threat.stereo_pan,
                    speech=threat.guidance_text,
                    haptic_pattern=haptic,
                    threat_id=threat.threat_id,
                    distance_m=threat.distance_m,
                    ttc_s=threat.ttc_s,
                    timestamp=ts,
                )

        # 2. Announce significant environment context transitions (e.g., entering ROAD_TRAFFIC or INDOOR_HOME)
        ctx = assessment.context
        if ctx.just_changed and (ts - self._last_context_announce_ts) >= 4.0:
            self._last_context_announce_ts = ts
            self._last_global_alert_ts = ts
            self._last_global_priority = AlertPriority.INFO

            is_road = ctx.context in (EnvironmentContext.ROAD_TRAFFIC, EnvironmentContext.OUTDOOR_WALKWAY)
            earcon = "context_road" if is_road else "context_home"
            label_map = {
                EnvironmentContext.ROAD_TRAFFIC: "Road mode, watching for traffic",
                EnvironmentContext.OUTDOOR_WALKWAY: "Outdoor sidewalk mode",
                EnvironmentContext.INDOOR_PUBLIC: "Indoor corridor mode",
                EnvironmentContext.INDOOR_HOME: "Home mode",
            }
            return AlertCommand(
                priority=int(AlertPriority.INFO),
                preempt=False,
                earcon=earcon,
                pan=0.0,
                speech=label_map.get(ctx.context, ctx.profile.display_name),
                haptic_pattern="soft",
                threat_id=f"ctx_{ctx.context.value}",
                distance_m=None,
                ttc_s=None,
                timestamp=ts,
            )

        # Decay global priority lock after 1.5s of quiet
        if (ts - self._last_global_alert_ts) > 1.5:
            self._last_global_priority = AlertPriority.NONE
        return None

    def _prune_old(self, now: float) -> None:
        stale = [k for k, v in self._last_fired_by_id.items() if (now - v) > 30.0]
        for k in stale:
            self._last_fired_by_id.pop(k, None)
            self._last_priority_by_id.pop(k, None)
