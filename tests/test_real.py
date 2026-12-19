"""Real-data track: unit tests for the components (no downloads needed) + guards on the committed real-data results."""
import json
import os

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from jetson_sim.real import common as C
from jetson_sim.real import dcase, esc50, mvtec

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "real")


def test_auroc_and_pauc_match_brute_force():
    rng = np.random.default_rng(0)
    y = rng.random(300) < 0.3
    s = rng.normal(size=300) + y * 0.8
    s[::7] = np.round(s[::7], 1)  # ties
    brute = np.mean([(p > n) + 0.5 * (p == n) for p in s[y] for n in s[~y]])
    assert abs(C.auroc(y, s) - brute) < 1e-9
    assert C.auroc(y, np.where(y, 1.0, 0.0)) == 1.0 and C.pauc(y, np.where(y, 1.0, 0.0)) == 1.0
    assert 0.0 <= C.pauc(y, s) <= C.auroc(y, s) + 0.2


def test_pauc_is_the_official_dcase_definition():
    """The DCASE 2020 baseline calls sklearn.metrics.roc_auc_score(y, s, max_fpr=0.1); our pAUC must equal it exactly."""
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(1)
    for i in range(60):
        n = int(rng.integers(20, 300))
        y = rng.random(n) < rng.uniform(0.1, 0.6)
        if y.all() or not y.any():
            continue
        s = rng.normal(size=n) + y * rng.uniform(0, 2)
        if i % 3 == 0:
            s = np.round(s, 1)
        assert abs(C.pauc(y, s) - metrics.roc_auc_score(y, s, max_fpr=0.1)) < 1e-9


def test_gauss_detector_catches_steady_and_transient_faults():
    """Per-machine Gaussian: a shifted spectrum (worn bearing) and a short click (valve) both score above normal clips."""
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 32)

    def clips(n, kind=None):
        L = base + rng.normal(0, 0.5, (n, 120, 32))
        if kind == "shift":
            L[:, :, 20:26] += 0.6
        if kind == "click":
            L[:, 60:62, :] += 4.0
        return L
    det = dcase.GaussDetector(clips(120))
    normal = det.score(clips(40))
    for kind in ("shift", "click"):
        bad = det.score(clips(40, kind))
        y = np.r_[np.zeros(40, bool), np.ones(40, bool)]
        assert C.auroc(y, np.r_[normal, bad]) > 0.95, kind


def test_tap_exposes_intermediate_and_prunes(tmp_path):
    w1, w2 = np.ones((4, 3), np.float32), np.ones((3, 2), np.float32)
    g = helper.make_graph([helper.make_node("MatMul", ["x", "w1"], ["h"]), helper.make_node("Relu", ["h"], ["r"]),
                           helper.make_node("MatMul", ["r", "w2"], ["y"])], "g",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])], [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
                          [numpy_helper.from_array(w1, "w1"), numpy_helper.from_array(w2, "w2")])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.save(m, tmp_path / "m.onnx")
    out = C.tap(str(tmp_path / "m.onnx"), ["r"], str(tmp_path / "t.onnx"))
    t = onnx.load(out)
    assert [o.name for o in t.graph.output] == ["r"] and len(t.graph.node) == 2 and len(t.graph.initializer) == 1
    r = C.run(C.session(out), np.ones((5, 4), np.float32))[0]  # batch made dynamic
    assert r.shape == (5, 3) and np.allclose(r, 4)


def test_autoencoder_learns_and_exports_identically(tmp_path):
    rng = np.random.default_rng(0)
    Z = (rng.normal(size=(1024, 8)) @ rng.normal(size=(8, 640))).astype(np.float32)  # rank-8 data: AE can fit it
    Z = (Z - Z.mean(0)) / Z.std(0)
    ae = dcase.AE()
    hist = ae.fit(Z, epochs=12, batch=64)
    assert hist[-1] < 0.5 * hist[0]  # regression guard: a ReLU bottleneck this narrow used to die (loss stuck at 1.0)
    mu, sd = np.zeros(640, np.float32), np.ones(640, np.float32)
    p = ae.to_onnx(str(tmp_path / "ae.onnx"), mu, sd)
    got = C.session(p).run(None, {"x": Z[:16]})[0]
    assert np.allclose(got, ae.forward(Z[:16]), atol=1e-4)


def test_yamnet_frontend_shapes_and_mel_matrix():
    assert esc50.MEL.shape == (257, 64) and np.all(esc50.MEL[0] == 0)  # DC bin excluded, as in tf.signal
    assert np.all(esc50.MEL.max(0) > 0.5)  # every band has a peak
    p = esc50.patches(np.random.default_rng(0).normal(0, 0.1, 5 * 16000).astype(np.float32))
    assert p.shape[1:] == (1, 96, 64) and len(p) == 9


def test_dcase_logmel_matches_librosa(tmp_path):
    librosa = pytest.importorskip("librosa")
    import wave
    x = (0.3 * np.sin(2 * np.pi * 440 * np.arange(32000) / 16000) + 0.05 * np.random.default_rng(0).normal(size=32000)).astype(np.float32)
    path = str(tmp_path / "a.wav")
    with wave.open(path, "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((x * 32767).astype(np.int16).tobytes())
    xr = dcase.read_wav(path)
    ref = 10 * np.log10(librosa.feature.melspectrogram(y=xr, sr=16000, n_fft=1024, hop_length=512, n_mels=128, power=2.0) + np.finfo(np.float32).eps)
    mine = dcase.vectors(path)[:, :128]
    assert np.abs(ref.T[: len(mine)] - mine).max() < 0.05


def test_coreset_is_farthest_point_and_patch_features_shape():
    rng = np.random.default_rng(0)
    x = (rng.random((2000, 2)) ** 3 @ rng.normal(size=(2, 32))).astype(np.float32)  # skewed 2-d manifold in 32-d
    bank = mvtec.coreset(x, 0.02)
    assert len(bank) == 40
    d_core = mvtec.nn_dist(x, bank).max()
    d_rand = mvtec.nn_dist(x, x[rng.choice(2000, 40, replace=False)]).max()
    assert d_core < d_rand  # k-centre covers the data better than a random subset
    f = mvtec.patch_features(rng.random((2, 128, 28, 28), dtype=np.float32), rng.random((2, 256, 14, 14), dtype=np.float32),
                             rng.normal(size=(384, 16)).astype(np.float32))
    assert f.shape == (2, 784, 16)


def _res(name):
    p = os.path.join(RES, name + ".json")
    if not os.path.exists(p):
        pytest.skip(f"{name} results not generated (python -m jetson_sim.real)")
    return json.load(open(p))


def test_real_results_int8_within_budget():
    """Committed real-data results: pretrained backbones keep INT8 within 2 pts of FP32 on every vision/audio-event task."""
    for name, f32, i8 in [("mvtec", lambda r: r["mean_auroc_fp32"], lambda r: r["mean_auroc_int8"]),
                          ("dfire", lambda r: r["fp32"]["any_alarm"]["auroc"], lambda r: r["int8"]["any_alarm"]["auroc"]),
                          ("cctv", lambda r: r["person_in_zone"]["mean_auroc_fp32"], lambda r: r["person_in_zone"]["mean_auroc_int8"]),
                          ("esc50", lambda r: r["fp32"]["acc"], lambda r: r["int8"]["acc"])]:
        r = _res(name)
        assert f32(r) - i8(r) <= 0.02, name
        assert i8(r) > (0.6 if name == "esc50" else 0.85), name  # ESC-50 is 50-way (chance 2%)


def test_real_results_beat_published_baselines():
    """Committed results: the edge detectors beat the official DCASE 2020 baseline and human listeners on ESC-50."""
    g = _res("dcase_gauss")
    assert g["mean_auc_confirm"] > g["mean_auc_baseline"] and g["types_beating_baseline_auc_confirm"] == 6
    assert g["mean_pauc_confirm"] > g["mean_pauc_baseline"]
    e = _res("esc50")
    assert e["int8"]["acc"] > e["human_accuracy_reference"] > e["piczak_cnn_baseline"]
    assert set(e["silence_gap_chosen_per_fold"].values()) <= set(esc50.GAPS)


def test_real_results_machine_sound_and_motion_gate():
    r = _res("dcase")
    assert r["mean_auc_fp32"] > 0.6  # well above chance on real machine faults
    assert all(v["int8_selected"] in v["int8_variants"] for v in r["types"].values())
    g = _res("cctv")["motion_gate"]
    assert g["auroc"] > 0.9 and g["recall_moving"] > 0.9 and g["skip_rate"] > 0.2


def test_mixed_precision_rescues_depthwise_audio_cnn():
    """YAMNet (MobileNet-v1 style) collapses under plain INT8; the label-free sensitivity rule must restore it."""
    q = _res("esc50")["quantization"]
    assert q["cosine_trace"][0] < 0.8 and q["feature_cosine_vs_fp32"] >= 0.98
    assert 0 < len(q["fp32_nodes"]) <= 10 and q["fp32_flop_share"] < 0.5
