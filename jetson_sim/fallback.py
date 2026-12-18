"""Failure detection + graceful-degradation policies for the edge node.

Each policy is a small, independently testable state machine. The controller turns
observations (latencies, temperatures, shadow-model agreement, sensor statistics) into
actions and emits `health` events so the central server always knows the node's mode.

  Failure                       Detection                           Fallback action
  ----------------------------  ----------------------------------  --------------------------------------
  INT8 accuracy drift           FP32 shadow inference on 1/N frames  step precision up INT8 -> FP16 -> FP32
  Overload / thermal throttle   p95 latency > budget, SoC temp      L1 halve analytics fps, L2 shed low-prio
  Camera blind/frozen/saturated frame statistics                    video degraded -> audio-only, discount
  Mic dead / clipping           RMS / clip ratio                    audio degraded -> video-only
  Uplink loss                   send failure                        store-and-forward (see uplink.py)
  Engine load failure           exception at session build          next precision in ladder
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .events import make_event


class PrecisionLadder:
    """Shadow-check INT8 against FP32 and escalate precision when agreement drops."""

    def __init__(self, ladder=("int8", "fp16", "fp32"), window=200, min_agreement=0.92, min_samples=50):
        self.ladder, self.idx = list(ladder), 0
        self.win, self.min_agree, self.min_samples = deque(maxlen=window), min_agreement, min_samples
        self.last_trigger_agreement = None

    @property
    def precision(self):
        return self.ladder[self.idx]

    @property
    def agreement(self):
        return float(np.mean(self.win)) if self.win else 1.0

    def record(self, quant_label: int, ref_label: int):
        """Returns new precision string if an escalation happened, else None."""
        self.win.append(1.0 if quant_label == ref_label else 0.0)
        if len(self.win) >= self.min_samples and self.agreement < self.min_agree and self.idx < len(self.ladder) - 1:
            self.idx += 1
            self.last_trigger_agreement = self.agreement
            self.win.clear()
            return self.precision
        return None

    def on_load_failure(self):
        if self.idx < len(self.ladder) - 1:
            self.idx += 1
            return self.precision
        raise RuntimeError("no precision left in ladder")


class LoadShedder:
    """Latency / thermal driven degradation levels with hysteresis.

    level 0: nominal | 1: analytics stride x2 | 2: also shed low-priority streams
    """

    def __init__(self, budget_ms: float, window: int = 60, recover_ratio: float = 0.6, recover_windows: int = 3,
                 temp_throttle_c: float = 85.0, temp_critical_c: float = 95.0):
        self.budget, self.lat = budget_ms, deque(maxlen=window)
        self.recover_ratio, self.recover_windows = recover_ratio, recover_windows
        self.t_thr, self.t_crit = temp_throttle_c, temp_critical_c
        self.level, self._ok, self._temp_level = 0, 0, 0

    def p95(self):
        return float(np.percentile(self.lat, 95)) if self.lat else 0.0

    def record_latency(self, ms: float):
        self.lat.append(ms)
        if len(self.lat) < self.lat.maxlen // 2:
            return self.level
        if self.p95() > self.budget and self.level < 2:
            self.level += 1
            self.lat.clear()
            self._ok = 0
        elif self.p95() < self.recover_ratio * self.budget and self.level > self._temp_level:
            self._ok += 1
            if self._ok >= self.recover_windows:
                self.level -= 1
                self._ok = 0
                self.lat.clear()
        return self.level

    def record_temp(self, celsius: float):
        self._temp_level = 2 if celsius >= self.t_crit else 1 if celsius >= self.t_thr else 0
        self.level = max(self.level, self._temp_level)
        return self.level

    @property
    def stride(self):
        return 2 if self.level >= 1 else 1

    def active_streams(self, priorities: dict):
        """priorities: stream -> int (higher = more important). Level 2 drops the lowest tier."""
        if self.level < 2 or not priorities:
            return sorted(priorities)
        lo = min(priorities.values())
        keep = [s for s, p in priorities.items() if p > lo]
        return sorted(keep or priorities)


class SensorHealth:
    """Detect blind / frozen / saturated cameras and dead / clipping microphones."""

    def __init__(self, frozen_frames: int = 30):
        self.frozen_frames = frozen_frames
        self.still = {}

    def check_video(self, stream, small_t: np.ndarray, small_prev: np.ndarray | None):
        m = float(small_t.mean())
        if m < 0.03:
            return "camera_blind"
        if m > 0.97:
            return "camera_saturated"
        if small_prev is not None and float(np.abs(small_t - small_prev).max()) < 1e-6:
            self.still[stream] = self.still.get(stream, 0) + 1
            if self.still[stream] >= self.frozen_frames:
                return "camera_frozen"
        else:
            self.still[stream] = 0
        return None

    @staticmethod
    def check_audio(x: np.ndarray):
        rms = float(np.sqrt(np.mean(np.square(x))))
        if rms < 1e-4:
            return "mic_dead"
        if float(np.mean(np.abs(x) >= 0.999)) > 0.01:
            return "mic_clipping"
        return None


def health_event(device_id, zone, kind, severity="medium", ts=None, **extra):
    return make_event(device_id=device_id, zone=zone, source="health", type=kind, severity=severity,
                      confidence=1.0, ts=ts, **extra)
