"""ONNX models, INT8 quantization quality, benchmark harness."""
import json
import os

import numpy as np
import onnx
import pytest

from jetson_sim import bench, preprocess as pp
from jetson_sim.models import _run_batched, _session
from jetson_sim.synth import VideoScene


@pytest.mark.parametrize("mod", ["video", "audio"])
def test_models_are_valid_onnx_and_output_probabilities(models_dir, mod):
    for prec in ("fp32", "int8"):
        path = os.path.join(models_dir, f"{mod}_{prec}.onnx")
        onnx.checker.check_model(onnx.load(path))
        s = _session(path)
        shape = [2] + list(s.get_inputs()[0].shape[1:])
        P = s.run(None, {"input": np.random.default_rng(0).random(shape, dtype=np.float32)})[0]
        assert P.shape == (2, 5) and np.allclose(P.sum(1), 1, atol=1e-4) and (P >= 0).all()


def test_int8_model_is_qdq_and_smaller(models_dir):
    m = onnx.load(os.path.join(models_dir, "video_int8.onnx"))
    ops = {n.op_type for n in m.graph.node}
    assert {"QuantizeLinear", "DequantizeLinear"} <= ops
    assert os.path.getsize(os.path.join(models_dir, "video_int8.onnx")) < 0.4 * os.path.getsize(os.path.join(models_dir, "video_fp32.onnx"))


def test_int8_accuracy_delta_within_budget(models_dir):
    """Acceptance criterion: INT8 loses <= 3 accuracy points and agrees >= 93% with FP32 on unseen seeds."""
    X, y = [], []
    for c in range(5):
        for i in range(5):
            w = pp.clip_windows(VideoScene(c, 777_000 + 31 * c + i).clip(24), 3)
            X.append(w)
            y += [c] * len(w)
    X, y = np.concatenate(X), np.array(y)
    p32 = _run_batched(_session(os.path.join(models_dir, "video_fp32.onnx")), X).argmax(1)
    p8 = _run_batched(_session(os.path.join(models_dir, "video_int8.onnx")), X).argmax(1)
    acc32, acc8 = (p32 == y).mean(), (p8 == y).mean()
    assert acc32 >= 0.85
    assert acc32 - acc8 <= 0.03
    assert (p32 == p8).mean() >= 0.93


def test_streaming_run_reports_complete_metrics(models_dir):
    r = bench._run_config(dict(models_dir=models_dir, precision="int8", n_video=2, n_audio=2, ticks=30, threads=2, gating=True))
    for k in ("video_frames_per_s", "tick_latency_ms", "rss_peak_mb", "audio_rtf", "realtime_15fps", "gated_fraction"):
        assert k in r
    lat = r["tick_latency_ms"]
    assert 0 < lat["p50"] <= lat["p95"] <= lat["p99"]
    assert r["rss_peak_mb"] >= r["rss_base_mb"] > 0
    assert 0 <= r["gated_fraction"] < 1 and r["video_frames_per_s"] > 0


def test_published_results_schema():
    path = "results/latest.json"
    if not os.path.exists(path):
        pytest.skip("run `python -m jetson_sim bench` first")
    r = json.load(open(path))
    assert {"meta", "accuracy", "runs", "events", "int8_vs_fp32"} <= set(r)
    assert {r_["precision"] for r_ in r["runs"]} == {"fp32", "int8"}
    for m in ("video", "audio"):
        assert {"fp32", "int8", "delta_acc_clean", "agreement_clean"} <= set(r["accuracy"][m])
