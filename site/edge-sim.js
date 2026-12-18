/* Edge pipeline in JavaScript: a port of jetson_sim/synth.py, preprocess.py and fusion.py.
 * It lets the *real* INT8/FP32 ONNX models run on synthetic sensor streams inside the browser.
 * The maths matches the Python reference (the RNG differs, so streams are statistically, not bitwise, identical).
 * UMD: window.EdgeSim in the browser, module.exports in Node (validated by tests/test_site.py). */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.EdgeSim = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  const H = 180, W = 320, SR = 16000, IN = 96, HISTORY = 4;
  const VIDEO_CLASSES = ["normal", "intrusion", "spark", "smoke", "jam"];
  const AUDIO_CLASSES = ["normal", "bearing_fault", "impact", "alarm", "leak"];
  const TAU = 2 * Math.PI;

  // ------------------------------------------------------------------ seeded RNG (mulberry32 + Box-Muller)
  class Rng {
    constructor(seed) { this.s = (seed >>> 0) ^ 0x9e3779b9; this.spare = null; }
    random() {
      let t = (this.s = (this.s + 0x6d2b79f5) | 0);
      t = Math.imul(t ^ (t >>> 15), 1 | t);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    uniform(a, b) { return a + (b - a) * this.random(); }
    integers(a, b) { return a + Math.floor(this.random() * (b - a)); }
    choice(arr) { return arr[Math.floor(this.random() * arr.length)]; }
    normal(mu = 0, s = 1) {
      if (this.spare !== null) { const v = this.spare; this.spare = null; return mu + s * v; }
      let u = 0; while (u === 0) u = this.random();
      const v = this.random(), m = Math.sqrt(-2 * Math.log(u));
      this.spare = m * Math.sin(TAU * v);
      return mu + s * m * Math.cos(TAU * v);
    }
  }
  // shared gaussian table for per-pixel / per-sample noise (fast)
  const NT = 1 << 17, NOISE = new Float32Array(NT);
  (() => { const r = new Rng(12345); for (let i = 0; i < NT; i++) NOISE[i] = r.normal(); })();
  const noiseAt = (r) => r.integers(0, NT);

  // ------------------------------------------------------------------ video scene
  class VideoScene {
    constructor(label, seed) {
      const r = (this.rng = new Rng(seed));
      this.label = label;
      this.belt_y0 = r.integers(95, 115);
      this.belt_y1 = this.belt_y0 + r.integers(40, 55);
      this.period = r.uniform(14, 26);
      this.speed = label === 4 ? 0 : r.uniform(2, 5);
      this.base = r.uniform(55, 85);
      const bg = new Float32Array(H * W).fill(this.base);
      const nm = r.integers(3, 7);
      for (let i = 0; i < nm; i++) {
        const x0 = r.integers(0, W - 40), y0 = r.integers(0, 90), w = r.integers(20, 70), h = r.integers(15, 60), v = r.uniform(30, 120);
        for (let y = y0; y < Math.min(H, y0 + h); y++) for (let x = x0; x < Math.min(W, x0 + w); x++) bg[y * W + x] = v;
      }
      let o = noiseAt(r);
      for (let i = 0; i < H * W; i++) bg[i] += 3 * NOISE[(o + i) % NT];
      this.bg = bg;
      if (label === 4) {
        const n = r.integers(4, 8), px = r.uniform(180, 260);
        this.boxes = [];
        for (let i = 0; i < n; i++) this.boxes.push([px - i * r.uniform(14, 22), r.uniform(16, 26), r.uniform(150, 210)]);
      } else {
        const n = r.integers(2, 5);
        this.boxes = [];
        for (let i = 0; i < n; i++) this.boxes.push([r.uniform(0, W), r.uniform(16, 30), r.uniform(150, 210)]);
      }
      this.gain = 1.0;
      this.shake = r.random() < 0.25;
      this.px = r.random() < 0.5 ? r.uniform(25, 70) : r.uniform(250, 295);
      this.pvx = r.uniform(1.5, 3.5) * (this.px < 160 ? 1 : -1);
      this.py = r.uniform(35, 75);
      this.pint = r.choice([25, 230]);
      this.spark = [r.uniform(60, 260), r.uniform(30, 90)];
      this.smoke = [r.uniform(60, 260), r.uniform(100, 160)];
      this.smoke_r = r.uniform(16, 24);
      this.t = 0;
      this.f = new Float32Array(H * W);
    }
    next() {
      const r = this.rng, t = this.t, f = this.f;
      f.set(this.bg);
      const y0 = this.belt_y0, y1 = this.belt_y1;
      for (let x = 0; x < W; x++) {
        const v = 95 + 22 * Math.sin(TAU * (x - this.speed * t) / this.period);
        for (let y = y0; y < y1; y++) f[y * W + x] = v;
      }
      for (const b of this.boxes) {
        const M = W + 40, xx = (((b[0] + this.speed * t) % M) + M) % M - 20;
        const a = Math.max(0, Math.floor(xx)), e = Math.min(W, Math.floor(xx + b[1]));
        for (let y = y0 + 6; y < y1 - 6; y++) for (let x = a; x < e; x++) f[y * W + x] = b[2];
      }
      if (this.label === 1) {
        const X = this.px + this.pvx * t, py = this.py;
        for (let y = Math.max(0, Math.floor(py - 20)); y < Math.min(H, py + 42); y++)
          for (let x = Math.max(0, Math.floor(X - 10)); x < Math.min(W, X + 11); x++) {
            const body = ((x - X) / 9) ** 2 + ((y - py - 18) / 22) ** 2 < 1, head = (x - X) ** 2 + (y - py + 10) ** 2 < 49;
            if (body || head) f[y * W + x] = this.pint;
          }
      } else if (this.label === 2) {
        const [sx, sy] = this.spark, glow = r.uniform(20, 90);
        for (let y = Math.max(0, Math.floor(sy - 56)); y < Math.min(H, sy + 56); y++)
          for (let x = Math.max(0, Math.floor(sx - 56)); x < Math.min(W, sx + 56); x++)
            f[y * W + x] += glow * Math.exp(-((x - sx) ** 2 + (y - sy) ** 2) / 392);
        const n = r.integers(4, 12);
        for (let i = 0; i < n; i++) {
          const xi = Math.floor(Math.min(W - 2, Math.max(1, sx + r.normal(0, 18)))), yi = Math.floor(Math.min(H - 2, Math.max(1, sy + r.normal(0, 18))));
          for (let y = yi - 1; y < yi + 1; y++) for (let x = xi - 1; x < xi + 1; x++) f[y * W + x] = 255;
        }
      } else if (this.label === 3) {
        this.smoke[1] -= r.uniform(0.8, 1.8);
        this.smoke[0] += r.normal(0, 0.8);
        this.smoke_r += 0.9;
        const [sx, sy] = this.smoke, s1 = 2 * this.smoke_r ** 2, s2 = 2 * (0.7 * this.smoke_r) ** 2, R = 3.2 * this.smoke_r;
        for (let y = Math.max(0, Math.floor(sy - R - 12)); y < Math.min(H, sy + R); y++)
          for (let x = Math.max(0, Math.floor(sx - R)); x < Math.min(W, sx + R + 15); x++) {
            let a = 0.65 * Math.exp(-((x - sx) ** 2 + (y - sy) ** 2) / s1) + 0.35 * Math.exp(-((x - sx - 15) ** 2 + (y - sy + 12) ** 2) / s2);
            if (a > 0.8) a = 0.8;
            const i = y * W + x;
            f[i] = f[i] * (1 - a) + 175 * a;
          }
      }
      this.gain = Math.min(1.1, Math.max(0.9, this.gain + r.normal(0, 0.01)));
      let dy = 0, dx = 0;
      if (this.shake) { dy = r.integers(-1, 2); dx = r.integers(-1, 2); }
      const out = new Uint8ClampedArray(H * W), o = noiseAt(r), g = this.gain;
      for (let y = 0; y < H; y++) {
        const ys = (y - dy + H) % H;
        for (let x = 0; x < W; x++) {
          const xs = (x - dx + W) % W, i = y * W + x;
          out[i] = f[ys * W + xs] * g + 4 * NOISE[(o + i) % NT]; // clamped to 0..255
        }
      }
      this.t++;
      return out;
    }
  }

  // ------------------------------------------------------------------ video preprocessing
  const YS = new Int32Array(IN), XS = new Int32Array(IN);
  for (let i = 0; i < IN; i++) { YS[i] = Math.floor(i * (H - 3) / (IN - 1)); XS[i] = Math.floor(i * (W - 3) / (IN - 1)); }
  function downscale(frame) {
    const out = new Float32Array(IN * IN), k = 1 / (9 * 255);
    for (let j = 0; j < IN; j++) {
      const y = YS[j];
      for (let i = 0; i < IN; i++) {
        const x = XS[i];
        let s = 0;
        for (let dy = 0; dy < 3; dy++) { const b = (y + dy) * W + x; s += frame[b] + frame[b + 1] + frame[b + 2]; }
        out[j * IN + i] = s * k;
      }
    }
    return out;
  }
  /** writes [3,96,96] into dst at offset (AGC + two motion channels) */
  function videoTensor(t0, t1, t4, dst, off = 0) {
    const N = IN * IN;
    let m = 0; for (let i = 0; i < N; i++) m += t0[i];
    const g = Math.min(4, Math.max(0.5, 0.35 / (m / N + 1e-3)));
    for (let i = 0; i < N; i++) {
      dst[off + i] = t0[i] * g;
      dst[off + N + i] = 4 * Math.abs(t0[i] - t1[i]) * g;
      dst[off + 2 * N + i] = 4 * Math.abs(t0[i] - t4[i]) * g;
    }
    return dst;
  }
  const motionEnergy = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]); return s / a.length; };

  // ------------------------------------------------------------------ audio
  function biquad(x, type, f0, q) { // RBJ cookbook, in place
    const w = TAU * f0 / SR, c = Math.cos(w), al = Math.sin(w) / (2 * q);
    let b0, b1, b2;
    if (type === "hp") { b0 = (1 + c) / 2; b1 = -(1 + c); b2 = (1 + c) / 2; } else { b0 = (1 - c) / 2; b1 = 1 - c; b2 = (1 - c) / 2; }
    const a0 = 1 + al, a1 = -2 * c, a2 = 1 - al;
    let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    for (let i = 0; i < x.length; i++) {
      const y = (b0 * x[i] + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2) / a0;
      x2 = x1; x1 = x[i]; y2 = y1; y1 = y; x[i] = y;
    }
    return x;
  }
  function makeAudio(label, seed) {
    const r = new Rng(seed), n = SR, x = new Float32Array(n);
    const mains = r.choice([50, 60]);
    [1, 0.5, 0.3, 0.15].forEach((a, k) => { const ph = r.uniform(0, 6.28); for (let i = 0; i < n; i++) x[i] += a * 0.12 * Math.sin(TAU * mains * (k + 1) * i / SR + ph); });
    const wh = r.uniform(180, 420);
    for (let i = 0; i < n; i++) x[i] += 0.05 * Math.sin(TAU * wh * i / SR);
    const ns = r.uniform(0.01, 0.03); let o = noiseAt(r);
    for (let i = 0; i < n; i++) x[i] += ns * NOISE[(o + i * 7) % NT];
    if (label === 1) {
      const bpf = r.uniform(70, 160), res = r.uniform(3000, 5000), dec = r.uniform(6, 12), amp = r.uniform(0.08, 0.2);
      for (let i = 0; i < n; i++) { const t = i / SR; x[i] += amp * Math.exp(-((t * bpf) % 1) * dec) * Math.sin(TAU * res * t); }
    } else if (label === 2) {
      const k = r.integers(1, 4);
      for (let j = 0; j < k; j++) {
        const t0 = Math.floor(r.uniform(0.05, 0.85) * n), L = Math.floor(0.12 * SR), fr = r.uniform(400, 1200), amp = r.uniform(0.4, 0.9);
        o = noiseAt(r);
        for (let i = 0; i < L && t0 + i < n; i++)
          x[t0 + i] += amp * (NOISE[(o + i) % NT] * Math.exp(-i / (0.015 * SR)) + Math.sin(TAU * fr * i / SR) * Math.exp(-i / (0.04 * SR)));
      }
    } else if (label === 3) {
      if (r.random() < 0.5) {
        const f0 = r.uniform(600, 800), f1 = r.uniform(1100, 1500), rate = r.uniform(1.5, 3);
        let ph = 0;
        for (let i = 0; i < n; i++) { ph += TAU * (f0 + (f1 - f0) * 0.5 * (1 + Math.sin(TAU * rate * i / SR))) / SR; x[i] += 0.25 * Math.sin(ph); }
      } else {
        const fb = r.uniform(2000, 3200), gr = r.uniform(3, 6);
        for (let i = 0; i < n; i++) { const t = i / SR; if ((t * gr) % 1 < 0.5) x[i] += 0.25 * Math.sin(TAU * fb * t); }
      }
    } else if (label === 4) {
      const lo = r.uniform(3500, 4500), hi = r.uniform(6000, 7500), amp = r.uniform(0.06, 0.15);
      const h = new Float32Array(n); o = noiseAt(r);
      for (let i = 0; i < n; i++) h[i] = NOISE[(o + i * 3) % NT];
      for (let p = 0; p < 2; p++) { biquad(h, "hp", lo, 0.707); biquad(h, "lp", hi, 0.707); }
      let s = 0; for (let i = 0; i < n; i++) s += h[i] * h[i];
      const sd = Math.sqrt(s / n) + 1e-9;
      for (let i = 0; i < n; i++) x[i] += amp * h[i] / sd;
    }
    const g = r.uniform(0.6, 1.4);
    for (let i = 0; i < n; i++) x[i] = Math.max(-1, Math.min(1, x[i] * g));
    return x;
  }

  const N_FFT = 512, HOP = 496, N_MELS = 40, N_FRAMES = 32, NB = N_FFT / 2 + 1;
  const HANN = new Float32Array(N_FFT).map((_, i) => 0.5 - 0.5 * Math.cos(TAU * i / (N_FFT - 1)));
  const FB = (() => {
    const hz2mel = (f) => 2595 * Math.log10(1 + f / 700), mel2hz = (m) => 700 * (10 ** (m / 2595) - 1);
    const a = hz2mel(40), b = hz2mel(SR / 2), pts = [];
    for (let i = 0; i < N_MELS + 2; i++) pts.push(mel2hz(a + (b - a) * i / (N_MELS + 1)));
    const fb = [];
    for (let m = 0; m < N_MELS; m++) {
      const row = new Float32Array(NB), l = pts[m], c = pts[m + 1], r = pts[m + 2];
      for (let k = 0; k < NB; k++) { const f = k * SR / N_FFT; row[k] = Math.max(0, Math.min((f - l) / (c - l), (r - f) / (r - c))); }
      fb.push(row);
    }
    return fb;
  })();
  const REV = new Uint16Array(N_FFT);
  for (let i = 0, j = 0; i < N_FFT; i++) { REV[i] = j; let b = N_FFT >> 1; while (j & b) { j ^= b; b >>= 1; } j |= b; }
  function fftPower(re, im, out) {
    for (let i = 0; i < N_FFT; i++) { const j = REV[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
    for (let size = 2; size <= N_FFT; size <<= 1) {
      const h = size >> 1, ang = -TAU / size;
      for (let s = 0; s < N_FFT; s += size)
        for (let k = 0; k < h; k++) {
          const wr = Math.cos(ang * k), wi = Math.sin(ang * k), a = s + k, b = a + h;
          const tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
          re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        }
    }
    for (let k = 0; k < NB; k++) out[k] = re[k] * re[k] + im[k] * im[k];
  }
  /** 16000 samples -> Float32Array [1,40,32] (standardised log-mel), written into dst at off */
  function logmel(x, dst, off = 0) {
    const re = new Float64Array(N_FFT), im = new Float64Array(N_FFT), pw = new Float64Array(NB), mel = new Float64Array(N_MELS * N_FRAMES);
    for (let fI = 0; fI < N_FRAMES; fI++) {
      for (let i = 0; i < N_FFT; i++) { re[i] = x[fI * HOP + i] * HANN[i]; im[i] = 0; }
      fftPower(re, im, pw);
      for (let m = 0; m < N_MELS; m++) { let s = 0; const row = FB[m]; for (let k = 0; k < NB; k++) s += pw[k] * row[k]; mel[m * N_FRAMES + fI] = Math.log(s + 1e-6); }
    }
    let mu = 0; for (const v of mel) mu += v; mu /= mel.length;
    let sd = 0; for (const v of mel) sd += (v - mu) ** 2; sd = Math.sqrt(sd / mel.length) + 1e-6;
    for (let i = 0; i < mel.length; i++) dst[off + i] = (mel[i] - mu) / sd;
    return dst;
  }

  // ------------------------------------------------------------------ fusion (port of fusion.py)
  const FUSION_RULES = {
    "spark|impact": ["electrical_arc_fault", "critical"], "smoke|leak": ["gas_leak_or_fire", "critical"],
    "smoke|alarm": ["fire_alarm_confirmed", "critical"], "intrusion|alarm": ["safety_zone_breach", "high"],
    "jam|bearing_fault": ["drive_train_failure", "high"], "jam|impact": ["conveyor_jam_collision", "high"],
  };
  const SINGLE = {
    "video|intrusion": "high", "video|spark": "medium", "video|smoke": "high", "video|jam": "medium",
    "audio|bearing_fault": "medium", "audio|impact": "low", "audio|alarm": "medium", "audio|leak": "medium",
  };
  class Fusion {
    constructor(o = {}) {
      this.device = o.device || "jetson-orin-nano-web"; this.win = o.window_s || 2; this.cool = o.cooldown_s ?? 20;
      this.k = { video: o.k || 4, audio: 2 }; this.n = { video: o.n || 6, audio: 3 }; this.minConf = o.min_conf || 0.6;
      this.hist = {}; this.recent = {}; this.last = {}; this.degraded = {}; this.seq = 0; this.model = o.model || {};
    }
    _deb(key, mod, cls, p) {
      const h = (this.hist[key] = this.hist[key] || []);
      h.push([p >= this.minConf ? cls : 0, p]); if (h.length > this.n[mod]) h.shift();
      if (cls === 0) return null;
      const hits = h.filter((e) => e[0] === cls);
      return hits.length >= this.k[mod] ? hits.reduce((a, e) => a + e[1], 0) / hits.length : null;
    }
    _cooled(zone, typ, ts) { const k = zone + "|" + typ, l = this.last[k]; if (l !== undefined && ts - l < this.cool) return false; this.last[k] = ts; return true; }
    ingest(ts, zone, mod, probs) {
      let cls = 0; for (let i = 1; i < probs.length; i++) if (probs[i] > probs[cls]) cls = i;
      const conf = this._deb(zone + "|" + mod, mod, cls, probs[cls]);
      if (conf === null) return [];
      const name = (mod === "video" ? VIDEO_CLASSES : AUDIO_CLASSES)[cls], other = mod === "video" ? "audio" : "video";
      const rz = (this.recent[zone] = this.recent[zone] || {}); rz[mod] = [name, conf, ts];
      const out = [], o = rz[other];
      if (o && ts - o[2] <= this.win) {
        const v = mod === "video" ? [name, conf] : [o[0], o[1]], a = mod === "video" ? [o[0], o[1]] : [name, conf];
        const rule = FUSION_RULES[v[0] + "|" + a[0]];
        if (rule && this._cooled(zone, rule[0], ts))
          out.push(this._ev(ts, zone, "fused", rule[0], rule[1], 1 - (1 - v[1]) * (1 - a[1]), { modalities: { video: { class: v[0], p: +v[1].toFixed(3) }, audio: { class: a[0], p: +a[1].toFixed(3) } }, evidence: { snapshot: true, clip_s: 4 } }));
      }
      const sev = SINGLE[mod + "|" + name] || "low", deg = (this.degraded[zone] || new Set()).has(other);
      if (this._cooled(zone, mod + ":" + name, ts)) out.push(this._ev(ts, zone, mod, name, sev, conf * (deg ? 0.85 : 1)));
      return out;
    }
    _ev(ts, zone, source, type, severity, confidence, extra = {}) {
      const deg = [...(this.degraded[zone] || [])];
      const e = { schema: "1.0", event_id: `${this.device}-${String(++this.seq).padStart(8, "0")}`, ts: +ts.toFixed(3), device_id: this.device, zone, source, type, severity, confidence: +Math.min(1, confidence).toFixed(4), model: this.model, ...extra };
      if (deg.length) e.degraded = deg;
      return e;
    }
    setDegraded(zone, mod, flag) { const s = (this.degraded[zone] = this.degraded[zone] || new Set()); flag ? s.add(mod) : s.delete(mod); }
  }

  return { H, W, SR, IN, HISTORY, VIDEO_CLASSES, AUDIO_CLASSES, Rng, VideoScene, downscale, videoTensor, motionEnergy, makeAudio, logmel, Fusion, FUSION_RULES, N_MELS, N_FRAMES };
});
