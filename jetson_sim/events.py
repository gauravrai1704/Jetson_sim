"""Edge -> server JSON event contract (what replaces the raw video/audio uplink)."""
from __future__ import annotations

import itertools
import json
import time

SEVERITIES = ["info", "low", "medium", "high", "critical"]
SOURCES = ["video", "audio", "fused", "health"]
SCHEMA_VERSION = "1.0"
_counter = itertools.count(1)

# field -> (type(s), required)
_SCHEMA = {
    "schema": (str, True), "event_id": (str, True), "ts": ((int, float), True), "device_id": (str, True),
    "zone": (str, True), "source": (str, True), "type": (str, True), "severity": (str, True),
    "confidence": ((int, float), True), "model": (dict, True), "evidence": (dict, False),
    "modalities": (dict, False), "degraded": (list, False), "note": (str, False),
}


def make_event(*, device_id: str, zone: str, source: str, type: str, severity: str, confidence: float,
               model: dict | None = None, ts: float | None = None, **extra) -> dict:
    ev = {"schema": SCHEMA_VERSION, "event_id": f"{device_id}-{next(_counter):08d}",
          "ts": round(time.time() if ts is None else ts, 3), "device_id": device_id, "zone": zone,
          "source": source, "type": type, "severity": severity, "confidence": round(float(confidence), 4),
          "model": model or {}}
    ev.update(extra)
    return ev


def validate(ev: dict) -> list[str]:
    """Return a list of problems (empty == valid). Dependency-free schema check."""
    errs = []
    if not isinstance(ev, dict):
        return ["event is not an object"]
    for k, (t, req) in _SCHEMA.items():
        if k not in ev:
            if req:
                errs.append(f"missing field '{k}'")
        elif not isinstance(ev[k], t) or isinstance(ev[k], bool):
            errs.append(f"field '{k}' has wrong type {type(ev[k]).__name__}")
    unknown = set(ev) - set(_SCHEMA)
    if unknown:
        errs.append(f"unknown fields {sorted(unknown)}")
    if ev.get("severity") not in SEVERITIES:
        errs.append(f"bad severity {ev.get('severity')!r}")
    if ev.get("source") not in SOURCES:
        errs.append(f"bad source {ev.get('source')!r}")
    c = ev.get("confidence")
    if isinstance(c, (int, float)) and not 0.0 <= c <= 1.0:
        errs.append("confidence out of [0,1]")
    return errs


def size_bytes(ev: dict) -> int:
    return len(json.dumps(ev, separators=(",", ":")).encode())
