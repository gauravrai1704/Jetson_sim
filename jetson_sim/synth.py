"""Synthetic industrial video + audio generator (fully procedural, no real data).

Video: a fixed overhead camera over a conveyor cell (320x180 grayscale @ nominal 15 fps).
Audio: a contact/air microphone next to the drive motor (16 kHz mono, 1 s windows).

Every clip is generated from an integer seed, so the whole benchmark is bit-reproducible.
"""
from __future__ import annotations

import numpy as np

VIDEO_CLASSES = ["normal", "intrusion", "spark", "smoke", "jam"]
AUDIO_CLASSES = ["normal", "bearing_fault", "impact", "alarm", "leak"]

CAM_H, CAM_W = 180, 320
SR = 16000

_YY, _XX = np.mgrid[0:CAM_H, 0:CAM_W].astype(np.float32)


# ----------------------------------------------------------------------------- video
class VideoScene:
    """Procedural conveyor-cell scene. `label` selects the injected situation."""

    def __init__(self, label: int, seed: int):
        self.label = int(label)
        r = self.rng = np.random.default_rng(seed)
        self.belt_y0 = int(r.integers(95, 115))
        self.belt_y1 = self.belt_y0 + int(r.integers(40, 55))
        self.period = float(r.uniform(14, 26))
        self.speed = 0.0 if self.label == 4 else float(r.uniform(2.0, 5.0))
        self.base = float(r.uniform(55, 85))
        # static machinery
        bg = np.full((CAM_H, CAM_W), self.base, np.float32)
        for _ in range(int(r.integers(3, 7))):
            x0, y0 = int(r.integers(0, CAM_W - 40)), int(r.integers(0, 90))
            w, h = int(r.integers(20, 70)), int(r.integers(15, 60))
            bg[y0:y0 + h, x0:x0 + w] = float(r.uniform(30, 120))
        bg += r.normal(0, 3, bg.shape).astype(np.float32)  # fixed texture
        self.bg = bg
        # boxes on belt (x position, width, brightness)
        n_box = int(r.integers(2, 5)) if self.label != 4 else int(r.integers(4, 8))
        if self.label == 4:  # jam: boxes piled up near the outfeed
            pile_x = float(r.uniform(180, 260))
            self.boxes = [[pile_x - i * float(r.uniform(14, 22)), float(r.uniform(16, 26)), float(r.uniform(150, 210))]
                          for i in range(n_box)]
        else:
            self.boxes = [[float(r.uniform(0, CAM_W)), float(r.uniform(16, 30)), float(r.uniform(150, 210))]
                          for _ in range(n_box)]
        self.gain = 1.0
        self.shake = bool(r.random() < 0.25)
        # situation-specific state
        self.px = float(r.uniform(25, 70)) if r.random() < 0.5 else float(r.uniform(250, 295))
        self.pvx = float(r.uniform(1.5, 3.5)) * (1 if self.px < 160 else -1)
        self.py = float(r.uniform(35, 75))
        self.pint = float(r.choice([25.0, 230.0]))
        self.spark_xy = (float(r.uniform(60, 260)), float(r.uniform(30, 90)))
        self.smoke_xy = [float(r.uniform(60, 260)), float(r.uniform(100, 160))]
        self.smoke_r = float(r.uniform(16, 24))
        self.t = 0

    def next_frame(self) -> np.ndarray:
        r, t = self.rng, self.t
        f = self.bg.copy()
        # moving belt texture
        y0, y1 = self.belt_y0, self.belt_y1
        stripes = 95 + 22 * np.sin(2 * np.pi * (_XX[0] - self.speed * t) / self.period)
        f[y0:y1] = stripes[None, :]
        for b in self.boxes:
            x = (b[0] + self.speed * t) % (CAM_W + 40) - 20
            xi0, xi1 = int(max(0, x)), int(min(CAM_W, x + b[1]))
            if xi1 > xi0:
                f[y0 + 6:y1 - 6, xi0:xi1] = b[2]
        if self.label == 1:  # person walking through restricted zone
            x = self.px + self.pvx * t
            body = ((_XX - x) / 9) ** 2 + ((_YY - self.py - 18) / 22) ** 2 < 1
            head = ((_XX - x) ** 2 + (_YY - self.py + 10) ** 2) < 49
            f[body | head] = self.pint
        elif self.label == 2:  # welding / electrical sparks with glow flicker
            sx, sy = self.spark_xy
            glow = float(r.uniform(20, 90))
            f += glow * np.exp(-((_XX - sx) ** 2 + (_YY - sy) ** 2) / (2 * 14.0 ** 2))
            for _ in range(int(r.integers(4, 12))):
                dx, dy = r.normal(0, 18, 2)
                xi, yi = int(np.clip(sx + dx, 1, CAM_W - 2)), int(np.clip(sy + dy, 1, CAM_H - 2))
                f[yi - 1:yi + 1, xi - 1:xi + 1] = 255
        elif self.label == 3:  # smoke plume rising and expanding
            self.smoke_xy[1] -= float(r.uniform(0.8, 1.8))
            self.smoke_xy[0] += float(r.normal(0, 0.8))
            self.smoke_r += 0.9
            sx, sy = self.smoke_xy
            a = 0.65 * np.exp(-((_XX - sx) ** 2 + (_YY - sy) ** 2) / (2 * self.smoke_r ** 2))
            a += 0.35 * np.exp(-((_XX - sx - 15) ** 2 + (_YY - sy + 12) ** 2) / (2 * (0.7 * self.smoke_r) ** 2))
            a = np.clip(a, 0, 0.8)
            f = f * (1 - a) + 175 * a
        # global effects: auto-exposure drift, camera shake, sensor noise
        self.gain = float(np.clip(self.gain + r.normal(0, 0.01), 0.9, 1.1))
        f *= self.gain
        if self.shake:
            f = np.roll(f, (int(r.integers(-1, 2)), int(r.integers(-1, 2))), axis=(0, 1))
        f += r.normal(0, 4, f.shape).astype(np.float32)
        self.t += 1
        return np.clip(f, 0, 255).astype(np.uint8)

    def clip(self, n: int) -> np.ndarray:
        return np.stack([self.next_frame() for _ in range(n)])


def make_video_clips(n_per_class: int, clip_len: int, seed: int):
    clips, labels = [], []
    for c in range(len(VIDEO_CLASSES)):
        for i in range(n_per_class):
            clips.append(VideoScene(c, seed * 100_003 + c * 10_007 + i).clip(clip_len))
            labels.append(c)
    return np.stack(clips), np.array(labels, np.int64)


# ----------------------------------------------------------------------------- audio
def make_audio(label: int, seed: int, dur: float = 1.0) -> np.ndarray:
    r = np.random.default_rng(seed)
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float32) / SR
    mains = float(r.choice([50.0, 60.0]))
    x = np.zeros(n, np.float32)
    for k, a in enumerate([1.0, 0.5, 0.3, 0.15], start=1):  # motor hum harmonics
        x += a * 0.12 * np.sin(2 * np.pi * mains * k * t + r.uniform(0, 6.28))
    whine = float(r.uniform(180, 420))
    x += 0.05 * np.sin(2 * np.pi * whine * t)
    x += r.normal(0, float(r.uniform(0.01, 0.03)), n).astype(np.float32)  # broadband floor
    if label == 1:  # bearing fault: periodic impulses exciting a 3-5 kHz resonance
        bpf = float(r.uniform(70, 160))
        res = float(r.uniform(3000, 5000))
        env = np.exp(-((t * bpf) % 1.0) * float(r.uniform(6, 12)))
        x += float(r.uniform(0.08, 0.2)) * env * np.sin(2 * np.pi * res * t)
    elif label == 2:  # impacts: 1-3 broadband transients with decay
        for _ in range(int(r.integers(1, 4))):
            t0 = int(r.uniform(0.05, 0.85) * n)
            L = int(0.12 * SR)
            seg = r.normal(0, 1, L).astype(np.float32) * np.exp(-np.arange(L) / (0.015 * SR))
            seg += np.sin(2 * np.pi * float(r.uniform(400, 1200)) * np.arange(L) / SR) * np.exp(-np.arange(L) / (0.04 * SR))
            x[t0:t0 + L] += float(r.uniform(0.4, 0.9)) * seg[: n - t0]
    elif label == 3:  # alarm: siren sweep or beeping
        if r.random() < 0.5:
            f0, f1, rate = float(r.uniform(600, 800)), float(r.uniform(1100, 1500)), float(r.uniform(1.5, 3))
            inst = f0 + (f1 - f0) * 0.5 * (1 + np.sin(2 * np.pi * rate * t))
            x += 0.25 * np.sin(2 * np.pi * np.cumsum(inst) / SR)
        else:
            fb = float(r.uniform(2000, 3200))
            gate = ((t * float(r.uniform(3, 6))) % 1.0) < 0.5
            x += 0.25 * gate * np.sin(2 * np.pi * fb * t)
    elif label == 4:  # leak: band-limited hiss 4-7 kHz
        w = r.normal(0, 1, n)
        spec = np.fft.rfft(w)
        freqs = np.fft.rfftfreq(n, 1 / SR)
        lo, hi = float(r.uniform(3500, 4500)), float(r.uniform(6000, 7500))
        spec[(freqs < lo) | (freqs > hi)] = 0
        hiss = np.fft.irfft(spec, n).astype(np.float32)
        x += float(r.uniform(0.06, 0.15)) * hiss / (hiss.std() + 1e-9)
    x *= float(r.uniform(0.6, 1.4))  # mic gain variation
    return np.clip(x, -1, 1).astype(np.float32)


def make_audio_clips(n_per_class: int, seed: int):
    xs, ys = [], []
    for c in range(len(AUDIO_CLASSES)):
        for i in range(n_per_class):
            xs.append(make_audio(c, seed * 100_003 + c * 10_007 + i))
            ys.append(c)
    return np.stack(xs), np.array(ys, np.int64)
