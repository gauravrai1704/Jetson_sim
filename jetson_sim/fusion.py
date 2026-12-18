"""Edge sensor fusion: per-window model outputs -> debounced, fused, rate-limited situation events.

Pipeline per zone (one camera + one microphone):
  1. k-of-n temporal debouncing per modality (suppresses single-frame flicker)
  2. cross-modal rule pairing inside a time window (video+audio corroboration)
  3. noisy-OR confidence fusion  p = 1 - (1-p_v)(1-p_a)
  4. per (zone, type) cooldown so a persisting situation is reported once, not 15x/s
"""
from __future__ import annotations

from collections import defaultdict, deque

from .events import make_event
from .synth import AUDIO_CLASSES, VIDEO_CLASSES

# (video class, audio class) -> (situation, severity)
FUSION_RULES = {
    ("spark", "impact"): ("electrical_arc_fault", "critical"),
    ("smoke", "leak"): ("gas_leak_or_fire", "critical"),
    ("smoke", "alarm"): ("fire_alarm_confirmed", "critical"),
    ("intrusion", "alarm"): ("safety_zone_breach", "high"),
    ("jam", "bearing_fault"): ("drive_train_failure", "high"),
    ("jam", "impact"): ("conveyor_jam_collision", "high"),
}
SINGLE_SEVERITY = {
    ("video", "intrusion"): "high", ("video", "spark"): "medium", ("video", "smoke"): "high", ("video", "jam"): "medium",
    ("audio", "bearing_fault"): "medium", ("audio", "impact"): "low", ("audio", "alarm"): "medium", ("audio", "leak"): "medium",
}


class Debouncer:
    """Confirm a non-normal class only if it is the argmax in >= k of the last n windows."""

    def __init__(self, k: int = 3, n: int = 5, min_conf: float = 0.5):
        self.k, self.n, self.min_conf = k, n, min_conf
        self.hist: dict = defaultdict(lambda: deque(maxlen=self.n))

    def update(self, key, cls: int, conf: float):
        h = self.hist[key]
        h.append((cls if conf >= self.min_conf else 0, conf))
        if cls == 0:
            return None
        hits = [c for c, _ in h if c == cls]
        if len(hits) >= self.k:
            return sum(p for c, p in h if c == cls) / len(hits)
        return None


class FusionEngine:
    def __init__(self, device_id="edge-01", window_s=2.0, cooldown_s=30.0, k=3, n=5, min_conf=0.5,
                 model_info=None, k_audio=2, n_audio=3):
        self.device_id, self.window_s, self.cooldown_s = device_id, window_s, cooldown_s
        # video windows arrive at camera rate (15 Hz), audio at 2 Hz -> separate k-of-n
        self.debs = {"video": Debouncer(k, n, min_conf), "audio": Debouncer(k_audio, n_audio, min_conf)}
        self.recent = defaultdict(dict)       # zone -> {modality: (cls_name, conf, ts)}
        self.last_emit = {}                   # (zone, type) -> ts
        self.model_info = model_info or {}
        self.degraded: dict = defaultdict(set)  # zone -> {"video", "audio"}
        self.stats = defaultdict(int)

    def set_degraded(self, zone, modality, flag=True):
        (self.degraded[zone].add if flag else self.degraded[zone].discard)(modality)

    def _cool(self, zone, typ, ts):
        last = self.last_emit.get((zone, typ))
        if last is not None and ts - last < self.cooldown_s:
            self.stats["suppressed_cooldown"] += 1
            return False
        self.last_emit[(zone, typ)] = ts
        return True

    def ingest(self, ts: float, zone: str, modality: str, probs) -> list[dict]:
        """Feed one model output. Returns 0..2 events (single-modality and/or fused)."""
        self.stats["windows"] += 1
        names = VIDEO_CLASSES if modality == "video" else AUDIO_CLASSES
        cls = int(max(range(len(probs)), key=lambda i: probs[i]))
        conf = self.debs[modality].update(zone, cls, float(probs[cls]))
        if conf is None:
            return []
        self.stats["confirmed"] += 1
        name = names[cls]
        self.recent[zone][modality] = (name, conf, ts)
        out = []
        other = "audio" if modality == "video" else "video"
        o = self.recent[zone].get(other)
        if o and ts - o[2] <= self.window_s:
            pair = (name, o[0]) if modality == "video" else (o[0], name)
            rule = FUSION_RULES.get(pair)
            if rule:
                pv, pa = (conf, o[1]) if modality == "video" else (o[1], conf)
                fused = 1 - (1 - pv) * (1 - pa)
                if self._cool(zone, rule[0], ts):
                    out.append(self._event(ts, zone, "fused", rule[0], rule[1], fused,
                                           modalities={"video": {"class": pair[0], "p": round(pv, 3)},
                                                       "audio": {"class": pair[1], "p": round(pa, 3)}},
                                           evidence={"snapshot": True, "clip_s": 4}))
        sev = SINGLE_SEVERITY.get((modality, name), "low")
        conf_single = conf * (0.85 if other in self.degraded[zone] else 1.0)  # can't corroborate -> discount
        if self._cool(zone, f"{modality}:{name}", ts):
            out.append(self._event(ts, zone, modality, name, sev, conf_single,
                                   evidence={"snapshot": modality == "video" and sev in ("high", "critical")}))
        for e in out:
            self.stats[f"emitted_{e['source']}"] += 1
        return out

    def _event(self, ts, zone, source, typ, sev, conf, **extra):
        deg = sorted(self.degraded[zone])
        if deg:
            extra["degraded"] = deg
        return make_event(device_id=self.device_id, zone=zone, source=source, type=typ, severity=sev,
                          confidence=min(1.0, conf), model=self.model_info, ts=ts, **extra)
