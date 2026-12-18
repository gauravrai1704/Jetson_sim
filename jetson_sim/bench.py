"""Reproducible FP32 vs INT8 multi-stream video + audio pre-analysis benchmark.

For each (precision, #streams) configuration a *fresh subprocess* replays N synthetic
camera streams (15 fps) and N microphone streams (1 s windows) through the full edge
path -- decode-equivalent frame copy, downscale, motion channels, batched ONNX inference,
log-mel + audio inference -- and records throughput, latency percentiles and RAM.
Accuracy (clean + stressed sensor conditions) is measured once on a held-out seed.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import platform
import threading
import time

import numpy as np

from . import preprocess as pp
from .events import size_bytes
from .fusion import FUSION_RULES, FusionEngine
from .synth import AUDIO_CLASSES, VIDEO_CLASSES, VideoScene, make_audio

CAM_FPS = 15
TEST_SEED = 4242


# ----------------------------------------------------------------------------- helpers
def _rss_mb():
    import psutil
    return psutil.Process().memory_info().rss / 2**20


class _PeakRSS(threading.Thread):
    def __init__(self, period=0.005):
        super().__init__(daemon=True)
        self.peak, self.period, self._stop = _rss_mb(), period, threading.Event()

    def run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, _rss_mb())
            time.sleep(self.period)

    def stop(self):
        self._stop.set()
        self.join()
        self.peak = max(self.peak, _rss_mb())
        return self.peak


def _session(path, threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def _pct(a):
    a = np.asarray(a, float)
    return {"mean": round(float(a.mean()), 3), "p50": round(float(np.percentile(a, 50)), 3),
            "p95": round(float(np.percentile(a, 95)), 3), "p99": round(float(np.percentile(a, 99)), 3)}


def macro_f1(y, p, k):
    f = []
    for c in range(k):
        tp = np.sum((p == c) & (y == c))
        fp, fn = np.sum((p == c) & (y != c)), np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


# ----------------------------------------------------------------------------- accuracy
def stress_video(clip, rng):
    """Low light (x0.45 gain) + heavy sensor noise -- typical night shift / dusty lens."""
    f = clip.astype(np.float32) * 0.45 + rng.normal(0, 12, clip.shape)
    return np.clip(f, 0, 255).astype(np.uint8)


def stress_audio(x, rng, snr_db=0.0):
    """Add coloured factory noise at the given SNR."""
    n = np.cumsum(rng.normal(0, 1, x.shape), axis=-1)
    n = n - np.convolve(n, np.ones(64) / 64, mode="same") if n.ndim == 1 else n
    n = n / (n.std() + 1e-9) * x.std() / 10 ** (snr_db / 20)
    return np.clip(x + n, -1, 1).astype(np.float32)


def accuracy_suite(models_dir, n_video_clips=12, n_audio=60, threads=0):
    from .models import _run_batched
    rng = np.random.default_rng(TEST_SEED)
    out = {}
    # video
    Xc, Xs, yv = [], [], []
    for c in range(len(VIDEO_CLASSES)):
        for i in range(n_video_clips):
            clip = VideoScene(c, TEST_SEED * 7 + c * 1000 + i).clip(24)
            Xc.append(pp.clip_windows(clip, 3))
            Xs.append(pp.clip_windows(stress_video(clip, rng), 3))
            yv += [c] * len(Xc[-1])
    sets = {"video": (np.concatenate(Xc), np.concatenate(Xs), np.array(yv), VIDEO_CLASSES)}
    # audio
    xa = np.stack([make_audio(c, TEST_SEED * 7 + c * 1000 + i) for c in range(len(AUDIO_CLASSES)) for i in range(n_audio)])
    ya = np.repeat(np.arange(len(AUDIO_CLASSES)), n_audio)
    xs = np.stack([stress_audio(x, rng, 0.0) for x in xa])
    sets["audio"] = (pp.logmel(xa), pp.logmel(xs), ya, AUDIO_CLASSES)
    for mod, (Xclean, Xstress, y, classes) in sets.items():
        res, preds = {}, {}
        for prec in ("fp32", "int8"):
            s = _session(os.path.join(models_dir, f"{mod}_{prec}.onnx"), threads)
            res[prec] = {}
            for cond, X in (("clean", Xclean), ("stressed", Xstress)):
                P = _run_batched(s, X)
                p = P.argmax(1)
                preds[(prec, cond)] = (p, P)
                cm = np.zeros((len(classes), len(classes)), int)
                np.add.at(cm, (y, p), 1)
                res[prec][cond] = {"acc": round(float((p == y).mean()), 4), "macro_f1": round(macro_f1(y, p, len(classes)), 4),
                                   "confusion": cm.tolist()}
        for cond in ("clean", "stressed"):
            res[f"delta_acc_{cond}"] = round(res["int8"][cond]["acc"] - res["fp32"][cond]["acc"], 4)
            res[f"agreement_{cond}"] = round(float((preds[("fp32", cond)][0] == preds[("int8", cond)][0]).mean()), 4)
            res[f"mean_abs_dprob_{cond}"] = round(float(np.abs(preds[("fp32", cond)][1] - preds[("int8", cond)][1]).mean()), 5)
        res["classes"], res["n_samples"] = classes, int(len(y))
        out[mod] = res
    return out


# ----------------------------------------------------------------------------- streaming run (child)
def _run_config(cfg):
    """Executed in a fresh process. Returns a metrics dict."""
    models_dir, prec, nv, na, ticks, threads, gating = (cfg[k] for k in
                                                       ("models_dir", "precision", "n_video", "n_audio", "ticks", "threads", "gating"))
    # synthetic camera feeds: a pool of pre-rendered clips (counts as "decoded" frames in memory)
    pool = [VideoScene(i % 5, 900 + i).clip(48) for i in range(10)]
    audio_pool = [make_audio(i % 5, 900 + i, dur=2.0) for i in range(10)]
    base = _rss_mb()
    mon = _PeakRSS()
    mon.start()
    sv, sa = _session(os.path.join(models_dir, f"video_{prec}.onnx"), threads), _session(os.path.join(models_dir, f"audio_{prec}.onnx"), threads)
    after_load = _rss_mb()
    # warm-up (lazy allocations, kernel selection)
    for _ in range(3):
        sv.run(None, {"input": np.zeros((max(nv, 1), 3, pp.IN_HW, pp.IN_HW), np.float32)})
        if na:
            sa.run(None, {"input": np.zeros((na, 1, pp.N_MELS, pp.N_FRAMES), np.float32)})
    hist = [[pp.downscale(pool[s % 10][0])] * (pp.HISTORY + 1) for s in range(nv)]
    last_me = [1e9] * nv
    since = [0] * nv
    lat, pre_ms, inf_ms, alat, batch_sizes = [], [], [], [], []
    frames_in = inferred = 0
    t_start = time.perf_counter()
    for t in range(ticks):
        t0 = time.perf_counter()
        batch, idx = [], []
        for s in range(nv):
            frame = pool[(s * 3 + t // 48) % 10][t % 48].copy()  # simulate decoder output buffer
            small = pp.downscale(frame)
            h = hist[s]
            h.pop(0)
            h.append(small)
            frames_in += 1
            since[s] += 1
            run = True
            if gating:  # edge pre-filter: infer on scene change or at least every 3rd frame (5 fps)
                me = pp.motion_energy(h[-1], h[-2])
                run = abs(me - last_me[s]) > 0.004 or since[s] >= 3
                if run:
                    last_me[s] = me
            if run:
                since[s] = 0
                batch.append(pp.video_tensor(h[-1], h[-2], h[0]))
                idx.append(s)
        t1 = time.perf_counter()
        if batch:
            sv.run(None, {"input": np.stack(batch)})
            inferred += len(batch)
            batch_sizes.append(len(batch))
        t2 = time.perf_counter()
        pre_ms.append((t1 - t0) * 1e3)
        inf_ms.append((t2 - t1) * 1e3)
        lat.append((t2 - t0) * 1e3)
        if na and t % CAM_FPS == CAM_FPS - 1:  # one 1-second audio window per mic per second
            a0 = time.perf_counter()
            off = (t // CAM_FPS) % 2 * 8000
            X = pp.logmel(np.stack([audio_pool[(m + t) % 10][off:off + pp.SR] for m in range(na)]))
            sa.run(None, {"input": X})
            alat.append((time.perf_counter() - a0) * 1e3)
    wall = time.perf_counter() - t_start
    peak = mon.stop()
    budget = 1000 / CAM_FPS
    audio_per_tick = (np.mean(alat) / CAM_FPS) if alat else 0.0
    per_tick = float(np.mean(lat)) + audio_per_tick
    return {
        "precision": prec, "n_video": nv, "n_audio": na, "gating": gating, "ticks": ticks, "threads": threads,
        "wall_s": round(wall, 3),
        "video_frames_per_s": round(frames_in / wall, 1),          # aggregate ingest throughput
        "video_inferences_per_s": round(inferred / wall, 1),
        "gated_fraction": round(1 - inferred / max(frames_in, 1), 3),
        "mean_batch": round(float(np.mean(batch_sizes)) if batch_sizes else 0, 2),
        "tick_latency_ms": _pct(lat), "preprocess_ms": _pct(pre_ms), "inference_ms": _pct(inf_ms),
        "audio_window_ms": _pct(alat) if alat else None,
        "audio_rtf": round(float(np.mean(alat)) / 1000, 5) if alat else None,
        "max_sustainable_fps_per_stream": round(1000 / per_tick, 1),
        "realtime_15fps": bool(np.percentile(lat, 95) + audio_per_tick <= budget),
        "rss_base_mb": round(base, 1), "rss_after_load_mb": round(after_load, 1), "rss_peak_mb": round(peak, 1),
        "rss_runtime_delta_mb": round(peak - base, 1),
    }


def _measure_event_sizes():
    """Mean JSON size of real events produced by the fusion engine for every rule."""
    eng = FusionEngine(device_id="edge-cell-07", cooldown_s=0, model_info={"name": "preanalysis-v1", "precision": "int8"})
    evs = []
    for i, (vc, ac) in enumerate(FUSION_RULES):
        pv = [0.02] * len(VIDEO_CLASSES)
        pv[VIDEO_CLASSES.index(vc)] = 0.9
        pa = [0.02] * len(AUDIO_CLASSES)
        pa[AUDIO_CLASSES.index(ac)] = 0.88
        for k in range(4):
            ts = 1_766_000_000 + i * 100 + k * 0.2
            evs += eng.ingest(ts, f"zone-{i}", "video", pv)
            evs += eng.ingest(ts + 0.05, f"zone-{i}", "audio", pa)
    sizes = [size_bytes(e) for e in evs]
    fused = [e for e in evs if e["source"] == "fused"]
    return {"n": len(evs), "bytes_mean": round(float(np.mean(sizes)), 1), "bytes_max": int(max(sizes)),
            "sample_fused_event": fused[0] if fused else None}


def host_info(threads):
    import onnxruntime as ort
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {"cpu": cpu, "logical_cores": os.cpu_count(), "threads": threads, "python": platform.python_version(),
            "onnxruntime": ort.__version__, "numpy": np.__version__, "platform": platform.platform(),
            "provider": "CPUExecutionProvider", "date": time.strftime("%Y-%m-%d %H:%M:%S")}


def run(models_dir="models", out_dir="results", streams=(1, 2, 4, 8, 16, 32), precisions=("fp32", "int8"),
        ticks=300, threads=None, quick=False, verbose=True):
    log = print if verbose else (lambda *a, **k: None)
    threads = threads or os.cpu_count()
    if quick:
        streams, ticks = (1, 4), 45
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(models_dir, "models.json")) as f:
        models_meta = json.load(f)
    log("== accuracy (held-out seed, clean + stressed sensors) ==")
    acc = accuracy_suite(models_dir, n_video_clips=4 if quick else 12, n_audio=20 if quick else 60, threads=threads)
    for m in ("video", "audio"):
        a = acc[m]
        log(f"  {m:5s} acc FP32 {a['fp32']['clean']['acc']:.3f} INT8 {a['int8']['clean']['acc']:.3f} "
            f"(delta {a['delta_acc_clean']:+.3f}) | stressed FP32 {a['fp32']['stressed']['acc']:.3f} "
            f"INT8 {a['int8']['stressed']['acc']:.3f} | agreement {a['agreement_clean']:.3f}")
    cfgs = [dict(models_dir=models_dir, precision=p, n_video=n, n_audio=n, ticks=ticks, threads=threads, gating=False)
            for p in precisions for n in streams]
    cfgs += [dict(models_dir=models_dir, precision=p, n_video=max(streams), n_audio=max(streams), ticks=ticks,
                  threads=threads, gating=True) for p in precisions]
    runs = []
    ctx = mp.get_context("spawn")
    log("== multi-stream throughput / latency / RAM (fresh process per config) ==")
    log(f"  {'prec':5s} {'streams':>7s} {'gate':>4s} {'frames/s':>9s} {'p50 ms':>7s} {'p95 ms':>7s} {'p99 ms':>7s} "
        f"{'audio ms':>8s} {'peak MB':>8s} {'RT@15':>5s}")
    for c in cfgs:
        with ctx.Pool(1) as pool:
            r = pool.apply(_run_config, (c,))
        runs.append(r)
        log(f"  {r['precision']:5s} {r['n_video']:7d} {'on' if r['gating'] else 'off':>4s} {r['video_frames_per_s']:9.1f} "
            f"{r['tick_latency_ms']['p50']:7.2f} {r['tick_latency_ms']['p95']:7.2f} {r['tick_latency_ms']['p99']:7.2f} "
            f"{(r['audio_window_ms'] or {}).get('p50', 0):8.2f} {r['rss_peak_mb']:8.1f} {'yes' if r['realtime_15fps'] else 'NO':>5s}")
    result = {"meta": {"host": host_info(threads), "camera_fps": CAM_FPS, "ticks": ticks, "test_seed": TEST_SEED,
                       "quick": quick, "models": models_meta},
              "accuracy": acc, "runs": runs, "events": _measure_event_sizes()}
    # INT8 vs FP32 speedup summary at each stream count
    sp = {}
    for n in streams:
        a = next(r for r in runs if r["precision"] == "fp32" and r["n_video"] == n and not r["gating"])
        b = next((r for r in runs if r["precision"] == "int8" and r["n_video"] == n and not r["gating"]), None)
        if b:
            sp[str(n)] = {"latency_speedup_p50": round(a["tick_latency_ms"]["p50"] / b["tick_latency_ms"]["p50"], 3),
                          "inference_speedup_p50": round(a["inference_ms"]["p50"] / b["inference_ms"]["p50"], 3),
                          "rss_saving_mb": round(a["rss_peak_mb"] - b["rss_peak_mb"], 1)}
    result["int8_vs_fp32"] = sp
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for name in (f"bench_{stamp}.json", "latest.json"):
        with open(os.path.join(out_dir, name), "w") as f:
            json.dump(result, f, indent=2)
    _write_csv(runs, os.path.join(out_dir, "latest_runs.csv"))
    log(f"results -> {out_dir}/latest.json")
    return result


def _write_csv(runs, path):
    cols = ["precision", "n_video", "n_audio", "gating", "video_frames_per_s", "video_inferences_per_s", "gated_fraction",
            "tick_p50_ms", "tick_p95_ms", "tick_p99_ms", "inference_p50_ms", "preprocess_p50_ms", "audio_p50_ms",
            "audio_rtf", "rss_peak_mb", "rss_runtime_delta_mb", "max_sustainable_fps_per_stream", "realtime_15fps"]
    with open(path, "w") as f:
        f.write(",".join(cols) + "\n")
        for r in runs:
            row = [r["precision"], r["n_video"], r["n_audio"], r["gating"], r["video_frames_per_s"], r["video_inferences_per_s"],
                   r["gated_fraction"], r["tick_latency_ms"]["p50"], r["tick_latency_ms"]["p95"], r["tick_latency_ms"]["p99"],
                   r["inference_ms"]["p50"], r["preprocess_ms"]["p50"], (r["audio_window_ms"] or {}).get("p50", ""),
                   r["audio_rtf"], r["rss_peak_mb"], r["rss_runtime_delta_mb"], r["max_sustainable_fps_per_stream"],
                   r["realtime_15fps"]]
            f.write(",".join(str(x) for x in row) + "\n")
