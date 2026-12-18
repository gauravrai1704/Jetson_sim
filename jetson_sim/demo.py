"""Live end-to-end demo: a simulated Jetson edge node (4 camera+mic zones) running the INT8
pre-analysis models, sensor fusion and fallback policies, uplinking JSON events to the
central server, which serves the live dashboard at http://127.0.0.1:8765/#live .

A scripted shift injects incidents and failures so every path is exercised in ~90 s:
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from . import preprocess as pp
from .bench import _session
from .events import size_bytes
from .fallback import LoadShedder, PrecisionLadder, SensorHealth, health_event
from .fusion import FusionEngine
from .synth import AUDIO_CLASSES, VIDEO_CLASSES, VideoScene, make_audio
from .uplink import HttpUplink

V = {n: i for i, n in enumerate(VIDEO_CLASSES)}
A = {n: i for i, n in enumerate(AUDIO_CLASSES)}
ZONES = ["press-line", "robot-cell", "paint-shop", "conveyor-B"]

# (start_s, end_s, zone_idx, video_label, audio_label)
INCIDENTS = [
    (6, 13, 1, "spark", "impact"),            # -> electrical_arc_fault (critical, fused)
    (16, 25, 0, "intrusion", "alarm"),        # -> safety_zone_breach (high, fused)
    (28, 37, 2, "smoke", "leak"),             # -> gas_leak_or_fire (critical, fused)
    (42, 54, 3, "normal", "bearing_fault"),   # camera blind in zone 3 -> audio-only, degraded flag
    (66, 75, 3, "jam", "bearing_fault"),      # -> drive_train_failure, during INT8 drift recovery
]
FAULTS = {
    "camera_blind": (40, 54, 3),   # zone 3 camera returns black frames
    "uplink_down": (56, 64),       # WAN outage -> store-and-forward
    "int8_drift": (58, 70),        # injected INT8 engine drift -> precision ladder escalates
    "thermal": (76, 86),           # SoC temperature ramp -> load shedding
}

C = {"critical": "\033[1;97;41m", "high": "\033[1;31m", "medium": "\033[33m", "low": "\033[36m", "info": "\033[2m",
     "end": "\033[0m", "dim": "\033[2m", "ok": "\033[32m", "b": "\033[1m"}


def _label_at(t, z):
    for s, e, zi, v, a in INCIDENTS:
        if zi == z and s <= t < e:
            return V[v], A[a]
    return 0, 0


def _in(t, key):
    f = FAULTS[key]
    return f[0] <= t < f[1]


def run(duration=90.0, speed=1.0, server_url=None, port=8765, models_dir="models", out_dir="results",
        quiet=False, color=True, gif=None, keep_serving=False):
    color = color and sys.stdout.isatty()
    col = (lambda k: C[k]) if color else (lambda k: "")
    say = (lambda *a: None) if quiet else print
    httpd = None
    if server_url is None:
        from .server import serve
        httpd, _store = serve(port=port, background=True, log_path=None)
        server_url = f"http://127.0.0.1:{port}"
        say(f"{col('b')}central server + dashboard: {server_url}/#live{col('end')}")
    os.makedirs(out_dir, exist_ok=True)
    sess = {"int8": (_session(f"{models_dir}/video_int8.onnx", 2), _session(f"{models_dir}/audio_int8.onnx", 1)),
            "fp32": (_session(f"{models_dir}/video_fp32.onnx", 2), _session(f"{models_dir}/audio_fp32.onnx", 1))}
    ladder = PrecisionLadder(ladder=("int8", "fp32"), window=90, min_agreement=0.85, min_samples=60)
    shed = LoadShedder(budget_ms=1000 / 15 * 0.6, window=30)
    health = SensorHealth(frozen_frames=30)
    eng = FusionEngine(device_id="jetson-orin-nx-01", cooldown_s=20, k=5, n=7, min_conf=0.6,
                       model_info={"name": "preanalysis-v1", "precision": "int8", "runtime": "onnxruntime"})
    up = HttpUplink(server_url)
    rng = np.random.default_rng(0)
    nz, fps = len(ZONES), 15
    scenes = [VideoScene(0, 1000 + z) for z in range(nz)]
    cur = [0] * nz
    hist = [[pp.downscale(scenes[z].next_frame())] * (pp.HISTORY + 1) for z in range(nz)]
    vid_degraded = [None] * nz
    all_events, log_rows, gif_frames = [], [], []
    stats = {"frames": 0, "inferences": 0, "shadow_checks": 0, "fallbacks": [], "max_queue": 0}
    raw_bps = nz * 3.2e6 / 8 + nz * 32e3 / 8  # 1080p H.265 + Opus per zone
    last_hb, t0_wall = 0.0, time.time()
    temp = 62.0
    base_ts = time.time()
    lat_hist = []

    def emit(evs, t):
        for e in evs:
            all_events.append(e)
            sev = e["severity"]
            extra = ""
            if e["source"] == "fused":
                m = e["modalities"]
                extra = f"  [video:{m['video']['class']} {m['video']['p']:.2f} + audio:{m['audio']['class']} {m['audio']['p']:.2f}]"
            if e.get("degraded"):
                extra += f"  degraded={e['degraded']}"
            say(f"{col('dim')}t={t:5.1f}s{col('end')} {col(sev)}{sev.upper():8s}{col('end')} {e['zone']:11s} "
                f"{e['source']:6s} {e['type']:24s} conf={e['confidence']:.2f}{extra}")
        sent = up.send(evs) if evs else up.buffer.drain(up._post)
        stats["max_queue"] = max(stats["max_queue"], len(up.buffer))
        return sent

    n_ticks = int(duration * fps)
    for tick in range(n_ticks):
        tw = time.perf_counter()
        t = tick / fps
        ts = base_ts + t
        events = []
        # ---- faults ---------------------------------------------------------------------
        up.online = not _in(t, "uplink_down")
        if tick == FAULTS["uplink_down"][0] * fps:
            say(f"{col('b')}!! WAN uplink down -> store-and-forward buffering{col('end')}")
        if tick == FAULTS["uplink_down"][1] * fps:
            say(f"{col('ok')}.. uplink restored, flushing {len(up.buffer)} buffered events in order{col('end')}")
        temp += 4.0 / fps if _in(t, "thermal") else (62.0 - temp) * 0.02  # ramp +4 C/s, then cool down
        temp = float(np.clip(temp + rng.normal(0, 0.05), 50, 99))
        # ---- per-zone video ------------------------------------------------------------
        batch, zs = [], []
        stride = shed.stride
        active = shed.active_streams({z: (1 if z == 3 else 2) for z in range(nz)})
        for z in range(nz):
            vl, _ = _label_at(t, z)
            cut = False
            if vl != cur[z]:
                scenes[z], cur[z], cut = VideoScene(vl, 5000 + tick * 10 + z), vl, True
            frame = scenes[z].next_frame()
            if FAULTS["camera_blind"][2] == z and _in(t, "camera_blind"):
                frame = (frame * 0.01).astype(np.uint8)
            stats["frames"] += 1
            if gif is not None and tick % 3 == 0:
                gif_frames.append((t, z, frame, vl))
            small = pp.downscale(frame)
            h = hist[z]
            h.pop(0)
            h.append(small)
            problem = health.check_video(z, small, h[-2])
            if cut or (vid_degraded[z] and not problem):
                # scene-cut guard: motion channels across a cut/recovery are meaningless -> reset history
                hist[z] = h = [small] * (pp.HISTORY + 1)
            if problem != vid_degraded[z]:
                if problem:
                    events.append(health_event(eng.device_id, ZONES[z], problem, "high", ts=ts,
                                               note="video degraded -> audio-only analytics for this zone"))
                    stats["fallbacks"].append((round(t, 1), f"{ZONES[z]}: {problem} -> audio-only"))
                else:
                    events.append(health_event(eng.device_id, ZONES[z], "camera_recovered", "info", ts=ts))
                eng.set_degraded(ZONES[z], "video", bool(problem))
                vid_degraded[z] = problem
            if problem or z not in active or tick % stride:
                continue
            batch.append(pp.video_tensor(h[-1], h[-2], h[0]))
            zs.append(z)
        prec = ladder.precision
        sv, sa = sess[prec]
        if batch:
            X = np.stack(batch)
            P = sv.run(None, {"input": X})[0]
            stats["inferences"] += len(batch)
            if _in(t, "int8_drift") and prec == "int8":  # fault injection: corrupted INT8 engine
                P = np.roll(P, 1, axis=1) if rng.random() < 0.5 else P
            if prec != "fp32" and tick % 3 == 0:  # FP32 shadow check on every 3rd batch
                j = (tick // 3) % len(batch)  # rotate the shadow-checked zone
                ref = sess["fp32"][0].run(None, {"input": X[j:j + 1]})[0]
                stats["shadow_checks"] += 1
                new = ladder.record(int(P[j].argmax()), int(ref[0].argmax()))
                if new:
                    say(f"{col('b')}!! INT8 drift: shadow agreement {ladder.last_trigger_agreement:.2f} < "
                        f"{ladder.min_agree:.2f} -> precision {new.upper()}{col('end')}")
                    events.append(health_event(eng.device_id, "node", "precision_escalated", "medium", ts=ts,
                                               note=f"int8 shadow agreement below threshold; now {new}"))
                    stats["fallbacks"].append((round(t, 1), f"INT8 drift -> {new}"))
                    eng.model_info = dict(eng.model_info, precision=new)
            for z, p in zip(zs, P):
                events += eng.ingest(ts, ZONES[z], "video", p.tolist())
        # ---- per-zone audio: 1 s windows, hop 0.5 s --------------------------------------
        if tick % (fps // 2) == 0:
            xs = []
            for z in range(nz):
                _, al = _label_at(t, z)
                xs.append(make_audio(al, 7000 + tick * 10 + z))
            Pa = sa.run(None, {"input": pp.logmel(np.stack(xs))})[0]
            for z, p in enumerate(Pa):
                events += eng.ingest(ts, ZONES[z], "audio", p.tolist())
        # ---- thermal / latency policy -----------------------------------------------------
        lvl_before = shed.level
        shed.record_temp(temp)
        lat_ms = (time.perf_counter() - tw) * 1e3
        lat_hist.append(lat_ms)
        shed.record_latency(lat_ms)
        if shed.level != lvl_before:
            what = {0: "nominal", 1: "analytics fps halved", 2: "low-priority streams shed"}[shed.level]
            say(f"{col('b')}!! SoC {temp:.1f} C -> load level {shed.level}: {what}{col('end')}")
            events.append(health_event(eng.device_id, "node", "load_level_changed", "medium" if shed.level else "info",
                                       ts=ts, note=f"temp={temp:.1f}C level={shed.level} ({what})"))
            stats["fallbacks"].append((round(t, 1), f"thermal {temp:.0f}C -> level {shed.level}"))
        # ---- heartbeat -----------------------------------------------------------------------
        if t - last_hb >= 10 or tick == n_ticks - 1:
            events.append(health_event(eng.device_id, "node", "heartbeat", "info", ts=ts, evidence={
                "raw_bytes_since_last": int(raw_bps * (t - last_hb)), "precision": ladder.precision,
                "soc_temp_c": round(temp, 1), "load_level": shed.level, "queue": len(up.buffer),
                "p95_ms": round(float(np.percentile(lat_hist[-150:], 95)), 2)}))
            last_hb = t
        emit(events, t)
        log_rows.append({"t": round(t, 3), "lat_ms": round(lat_ms, 3), "precision": ladder.precision,
                         "level": shed.level, "temp": round(temp, 2), "queue": len(up.buffer)})
        if speed > 0:
            sleep = (tick + 1) / fps / speed - (time.time() - t0_wall)
            if sleep > 0:
                time.sleep(sleep)
    up.online = True
    up.buffer.drain(up._post)
    raw_bytes = raw_bps * duration
    evb = sum(size_bytes(e) for e in all_events)
    summary = {
        "duration_s": duration, "zones": nz, "frames": stats["frames"], "inferences": stats["inferences"],
        "shadow_checks": stats["shadow_checks"], "events": len(all_events),
        "events_by_source": {s: sum(1 for e in all_events if e["source"] == s) for s in ("video", "audio", "fused", "health")},
        "fused_situations": [e["type"] for e in all_events if e["source"] == "fused"],
        "fallbacks": stats["fallbacks"], "max_queue": stats["max_queue"], "evicted": up.buffer.evicted,
        "uplink_bytes": up.bytes_sent, "event_json_bytes": evb, "raw_equivalent_bytes": int(raw_bytes),
        "reduction_factor": round(raw_bytes / max(up.bytes_sent, 1), 1),
        "tick_latency_ms_p95": round(float(np.percentile(lat_hist, 95)), 2), "final_precision": ladder.precision,
    }
    with open(os.path.join(out_dir, "demo_events.jsonl"), "w") as f:
        for e in all_events:
            f.write(json.dumps(e) + "\n")
    with open(os.path.join(out_dir, "demo_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "demo_timeline.json"), "w") as f:
        json.dump(log_rows[::3], f)
    summary["event_metrics"] = score_events(all_events, base_ts)
    with open(os.path.join(out_dir, "demo_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    say(f"\n{col('b')}== demo summary =={col('end')}")
    say(f"  {summary['frames']} frames / {summary['inferences']} inferences over {duration:.0f} s, 4 zones; "
        f"p95 tick latency {summary['tick_latency_ms_p95']} ms")
    say(f"  events: {summary['events_by_source']}  fused situations: {summary['fused_situations']}")
    say(f"  fallbacks exercised: {[f[1] for f in summary['fallbacks']]}")
    say(f"  uplink: {summary['uplink_bytes'] / 1e3:.1f} kB sent vs {raw_bytes / 1e6:.1f} MB raw-stream equivalent "
        f"-> {col('ok')}{summary['reduction_factor']:,.0f}x less{col('end')}")
    em = summary["event_metrics"]
    say(f"  event-level: precision {em['precision']:.2f}, incident recall {em['incident_recall']:.2f} "
        f"({em['tp']} TP / {em['fp']} FP; FP during injected INT8 drift: {em['fp_during_drift']})")
    if gif:
        _write_gif(gif_frames, gif)
        say(f"  mosaic -> {gif}")
    if httpd is not None:
        if keep_serving:
            say(f"\ndashboard still live at {server_url}/#live  (Ctrl-C to stop)")
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                pass
        httpd.shutdown()
    return summary


def score_events(events, base_ts, slack_s=2.0):
    """Grade non-health events against the scripted incidents (ground truth)."""
    from .fusion import FUSION_RULES
    tp = fp = fp_drift = 0
    hit = set()
    for e in events:
        if e["source"] == "health":
            continue
        t = e["ts"] - base_ts
        z = ZONES.index(e["zone"])
        ok = False
        for i, (s, en, zi, v, a) in enumerate(INCIDENTS):
            if zi != z or not (s - slack_s <= t <= en + slack_s):
                continue
            if (e["source"] == "video" and e["type"] == v) or (e["source"] == "audio" and e["type"] == a) or \
               (e["source"] == "fused" and FUSION_RULES.get((v, a), ("",))[0] == e["type"]):
                ok = True
                hit.add(i)
        if ok:
            tp += 1
        else:
            fp += 1
            fp_drift += int(_in(t, "int8_drift"))
    return {"tp": tp, "fp": fp, "fp_during_drift": fp_drift, "precision": round(tp / max(tp + fp, 1), 3),
            "precision_excl_injected_drift": round(tp / max(tp + fp - fp_drift, 1), 3),
            "incident_recall": round(len(hit) / len(INCIDENTS), 3), "incidents": len(INCIDENTS)}


def _write_gif(frames, path, max_s=90, scale=0.5):
    from PIL import Image, ImageDraw
    by_t = {}
    for t, z, f, vl in frames:
        if t <= max_s:
            by_t.setdefault(t, {})[z] = (f, vl)
    imgs = []
    tw, th = int(320 * scale), int(180 * scale)
    for t in sorted(by_t)[::3]:
        tiles = by_t[t]
        if len(tiles) < 4:
            continue
        canvas = Image.new("RGB", (2 * tw, 2 * th))
        d = ImageDraw.Draw(canvas)
        for z, (f, vl) in tiles.items():
            x, y = (z % 2) * tw, (z // 2) * th
            canvas.paste(Image.fromarray(f).resize((tw, th)).convert("RGB"), (x, y))
            alert = vl != 0
            d.rectangle([x, y, x + tw - 1, y + th - 1], outline=(230, 60, 60) if alert else (60, 60, 60), width=2 if alert else 1)
            d.text((x + 4, y + 3), f"{ZONES[z]} {VIDEO_CLASSES[vl] if alert else ''}", fill=(255, 220, 0) if alert else (220, 220, 220))
        d.text((2 * tw - 52, 2 * th - 13), f"t={t:4.1f}s", fill=(200, 200, 200))
        imgs.append(canvas.quantize(32, dither=Image.Dither.NONE))
    if imgs:
        imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=200, loop=0, optimize=True)
