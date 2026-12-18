"""The GitHub Pages live demo re-implements preprocessing + fusion in JavaScript (site/edge-sim.js).
These tests pin the JS port to the Python reference so the browser demo runs the *same* pipeline."""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from jetson_sim import preprocess, synth

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")


def _node(script, *args, env=None):
    return subprocess.check_output([NODE, "-e", script, *args], cwd=ROOT, timeout=300, env=env, stderr=subprocess.STDOUT).decode()


def test_js_preprocessing_matches_python(tmp_path):
    """Same raw frames / audio in -> same model input tensors out (downscale, AGC, motion channels, log-mel)."""
    frames = synth.VideoScene(2, 11).clip(5).astype(np.float32)  # spark scene
    audio = synth.make_audio(1, 12).astype(np.float32)  # bearing fault
    np.stack(frames).astype(np.float32).tofile(tmp_path / "frames.f32")
    audio.tofile(tmp_path / "audio.f32")
    script = r"""
const fs = require('fs'), S = require('./site/edge-sim.js'), d = process.argv[1];
const F = new Float32Array(fs.readFileSync(d + '/frames.f32').buffer.slice(0)), n = S.H * S.W;
const sm = [0,1,2,3,4].map(i => S.downscale(F.subarray(i * n, (i + 1) * n)));
const vt = S.videoTensor(sm[4], sm[3], sm[0], new Float32Array(3 * 96 * 96));
const A = new Float32Array(fs.readFileSync(d + '/audio.f32').buffer.slice(0));
const lm = S.logmel(A, new Float32Array(40 * 32));
fs.writeFileSync(d + '/vt.f32', Buffer.from(vt.buffer)); fs.writeFileSync(d + '/lm.f32', Buffer.from(lm.buffer));
"""
    _node(script, str(tmp_path))
    sm = [preprocess.downscale(f) for f in frames]
    ref_v = preprocess.video_tensor(sm[4], sm[3], sm[0]).astype(np.float32)
    ref_a = preprocess.logmel(audio).astype(np.float32)
    js_v = np.fromfile(tmp_path / "vt.f32", np.float32).reshape(ref_v.shape)
    js_a = np.fromfile(tmp_path / "lm.f32", np.float32).reshape(ref_a.shape)
    assert np.abs(js_v - ref_v).max() < 1e-4
    assert np.abs(js_a - ref_a).max() < 2e-3


def _ort_node_env():
    env = dict(os.environ)
    for d in [os.path.join(ROOT, "site", "node_modules"), os.environ.get("ORT_NODE_MODULES", "")]:
        if d and os.path.isdir(os.path.join(d, "onnxruntime-node")):
            env["NODE_PATH"] = d
            return env
    return None


def test_js_port_accuracy_with_real_models():
    """Browser pipeline (JS synth + preprocessing) through the repo's ONNX models keeps the Python accuracy."""
    env = _ort_node_env()
    if env is None:
        pytest.skip("onnxruntime-node not installed (npm install --prefix site)")
    out = subprocess.check_output([NODE, "site/validate-port.js", "models"], cwd=ROOT, env=env, timeout=600).decode()
    r = json.loads(out.strip().splitlines()[-1])
    assert r["video"]["int8"] >= 0.9 and r["video"]["fp32"] >= 0.9
    assert r["video"]["agreement"] >= 0.9
    assert r["audio"]["int8"] >= 0.95 and r["audio"]["fp32"] >= 0.95


def test_site_sources_present():
    for f in ["index.html", "live.js", "edge-sim.js", "infer-worker.js", "style.css"]:
        assert os.path.exists(os.path.join(ROOT, "site", f))
    html = open(os.path.join(ROOT, "site", "index.html")).read()
    assert 'src="live.js"' in html and 'src="edge-sim.js"' in html
