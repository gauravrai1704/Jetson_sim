"""Synthetic data generator + edge pre-processing."""
import numpy as np

from jetson_sim import preprocess as pp
from jetson_sim.synth import AUDIO_CLASSES, VideoScene, make_audio


def test_video_is_bit_reproducible():
    a, b = VideoScene(2, 123).clip(8), VideoScene(2, 123).clip(8)
    assert a.dtype == np.uint8 and a.shape == (8, 180, 320)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, VideoScene(2, 124).clip(8))


def test_video_classes_have_physical_signatures():
    me = lambda c: np.mean([pp.motion_energy(*pp.downscale(VideoScene(c, s).clip(3))[1:]) for s in range(6)])  # noqa
    assert me(4) < me(0), "jam (stopped belt) must have less motion than normal"
    sat = lambda c: np.mean([(VideoScene(c, s).clip(4) == 255).mean() for s in range(6)])  # noqa
    assert sat(2) > 5 * sat(0) + 1e-5, "sparks must create saturated pixels"


def test_audio_windows_are_valid():
    for c in range(len(AUDIO_CLASSES)):
        x = make_audio(c, 7)
        assert x.shape == (16000,) and x.dtype == np.float32
        assert np.abs(x).max() <= 1.0 and x.std() > 1e-3


def test_logmel_shape_and_normalisation():
    X = pp.logmel(np.stack([make_audio(c, 1) for c in range(5)]))
    assert X.shape == (5, 1, pp.N_MELS, pp.N_FRAMES)
    assert np.allclose(X.mean(axis=(1, 2, 3)), 0, atol=1e-4)
    assert np.allclose(X.std(axis=(1, 2, 3)), 1, atol=1e-3)


def test_video_tensor_agc_is_exposure_invariant():
    clip = VideoScene(0, 5).clip(6).astype(np.float32)
    dark = (clip * 0.5).astype(np.uint8)
    w1, w2 = pp.clip_windows(clip.astype(np.uint8), 1), pp.clip_windows(dark, 1)
    assert w1.shape == (2, 3, 96, 96)
    # brightness channel is normalised -> under-exposure changes it little
    assert abs(w1[:, 0].mean() - w2[:, 0].mean()) < 0.05
