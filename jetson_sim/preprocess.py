"""Edge pre-processing: what runs on the Jetson CPU/VIC before the network.

Video: 320x180 gray -> 96x96, 3 channels = [frame, |f_t - f_{t-1}|, |f_t - f_{t-4}|]
       (appearance + short-term and longer-term motion, so a single forward pass
        sees temporal context -- no recurrent state on the accelerator).
Audio: 1 s @16 kHz -> 40-band log-mel x 32 frames.
"""
from __future__ import annotations

import numpy as np

from .synth import CAM_H, CAM_W, SR

IN_HW = 96
HISTORY = 4  # frames of history needed for the motion channels

_ys = np.linspace(0, CAM_H - 3, IN_HW).astype(np.int64)
_xs = np.linspace(0, CAM_W - 3, IN_HW).astype(np.int64)


def downscale(frame: np.ndarray) -> np.ndarray:
    """3x3 area filter + sampling -> 96x96 float32 in [0,1] (anti-aliasing + sensor-noise
    suppression, like a hardware VIC/ISP scaler). Vectorised for batches."""
    f = frame.astype(np.float32)
    f = f[..., :-1, :] + f[..., 1:, :]
    f = f[..., :-1, :] + frame[..., 2:, :]  # rows y, y+1, y+2
    f = f[..., :, :-2] + f[..., :, 1:-1] + f[..., :, 2:]
    return f[..., _ys[:, None], _xs[None, :]] * (1.0 / (9 * 255.0))


AGC = True  # automatic gain normalisation (robustness to low light / exposure drift)


def video_tensor(small_t, small_t1, small_t4, agc: bool | None = None) -> np.ndarray:
    """Build the [3,96,96] (or [N,3,96,96]) network input from downscaled frames.

    With AGC, all three channels are scaled so the current frame has mean brightness 0.35
    (gain clipped to [0.5, 4]) -- a cheap, ISP-like normalisation that keeps the network's
    input distribution stable across lighting conditions.
    """
    agc = AGC if agc is None else agc
    if agc:
        g = np.clip(0.35 / (small_t.mean(axis=(-2, -1), keepdims=True) + 1e-3), 0.5, 4.0)
        small_t, small_t1, small_t4 = small_t * g, small_t1 * g, small_t4 * g
    return np.stack([small_t, 4.0 * np.abs(small_t - small_t1), 4.0 * np.abs(small_t - small_t4)], axis=-3).astype(np.float32)


def clip_windows(clip: np.ndarray, stride: int = 2) -> np.ndarray:
    """All model inputs from a [T,H,W] uint8 clip (t >= HISTORY)."""
    small = downscale(clip)
    idx = np.arange(HISTORY, len(clip), stride)
    return video_tensor(small[idx], small[idx - 1], small[idx - HISTORY])


def motion_energy(small_t: np.ndarray, small_t1: np.ndarray) -> float:
    return float(np.mean(np.abs(small_t - small_t1)))


# ----------------------------------------------------------------------------- audio
N_FFT, HOP, N_MELS, N_FRAMES = 512, 496, 40, 32


def _mel_fb(n_mels=N_MELS, n_fft=N_FFT, sr=SR, fmin=40.0, fmax=None):
    fmax = fmax or sr / 2
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)  # noqa: E731
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)  # noqa: E731
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1 / sr)
    fb = np.zeros((n_mels, len(bins)), np.float32)
    for m in range(n_mels):
        l, c, r = pts[m], pts[m + 1], pts[m + 2]
        fb[m] = np.clip(np.minimum((bins - l) / (c - l), (r - bins) / (r - c)), 0, None)
    return fb


_FB = _mel_fb()
_WIN = np.hanning(N_FFT).astype(np.float32)


def logmel(x: np.ndarray) -> np.ndarray:
    """[..., 16000] -> [..., 1, 40, 32] float32 (per-window standardised log-mel)."""
    x = np.asarray(x, np.float32)
    lead = x.shape[:-1]
    x = x.reshape(-1, x.shape[-1])
    idx = np.arange(N_FRAMES)[:, None] * HOP + np.arange(N_FFT)[None, :]
    frames = x[:, idx] * _WIN
    pw = np.abs(np.fft.rfft(frames, axis=-1)) ** 2
    mel = np.log(pw @ _FB.T + 1e-6)  # [B, 32, 40]
    mel = (mel - mel.mean(axis=(1, 2), keepdims=True)) / (mel.std(axis=(1, 2), keepdims=True) + 1e-6)
    return mel.transpose(0, 2, 1)[:, None].reshape(*lead, 1, N_MELS, N_FRAMES).astype(np.float32)
