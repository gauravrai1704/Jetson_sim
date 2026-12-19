"""DCASE 2020 Task 2 (MIMII + ToyADMOS): real machine-sound anomaly detection, FP32 vs INT8.

Re-implements the official DCASE 2020 Task 2 autoencoder baseline in numpy: 128-band log-mel (n_fft 1024, hop 512),
5 consecutive frames -> 640-d vectors, a dense AE 640-128-128-128-128-8-128-128-128-128-640 trained ONLY on normal
sounds; the anomaly score of a clip is its mean reconstruction error. AUC / pAUC (FPR <= 0.1) per machine ID, averaged
per machine type, compared with the official baseline. The AE is exported to ONNX and statically quantized to INT8.
"""
import glob
import json
import os
import wave

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from . import common as C
from .fetch import DATA, DCASE_TYPES

SR, N_FFT, HOP, N_MELS, FRAMES = 16000, 1024, 512, 128, 5
DIMS = [640, 128, 128, 128, 128, 8, 128, 128, 128, 128, 640]
LINEAR = {4, len(DIMS) - 2}  # bottleneck (128->8) and output layers have no ReLU: a ReLU bottleneck this narrow dies
# Official DCASE 2020 Task 2 baseline, development set (AUC %, pAUC %), from the challenge task description.
BASELINE = {"ToyCar": (78.77, 67.58), "ToyConveyor": (72.53, 60.43), "fan": (65.83, 52.45),
            "pump": (72.89, 59.99), "slider": (84.76, 66.53), "valve": (66.28, 50.98)}


def _mel_fb():
    def hz2mel(f):  # Slaney mel scale (librosa default)
        f = np.asarray(f, np.float64)
        lin = f / (200.0 / 3)
        return np.where(f >= 1000, 15 + np.log(np.maximum(f, 1e-9) / 1000) / (np.log(6.4) / 27), lin)

    def mel2hz(m):
        m = np.asarray(m, np.float64)
        return np.where(m >= 15, 1000 * np.exp((m - 15) * np.log(6.4) / 27), m * 200.0 / 3)

    freqs = np.linspace(0, SR / 2, N_FFT // 2 + 1)
    pts = mel2hz(np.linspace(hz2mel(0), hz2mel(SR / 2), N_MELS + 2))
    fb = np.zeros((N_MELS, len(freqs)))
    for i in range(N_MELS):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.maximum(0, np.minimum((freqs - lo) / (c - lo), (hi - freqs) / (hi - c)))
        fb[i] *= 2.0 / (hi - lo)  # Slaney area normalisation
    return fb.astype(np.float32)


FB = _mel_fb()
WIN = np.hanning(N_FFT + 1)[:-1].astype(np.float32)  # periodic Hann (librosa)


def read_wav(path):
    with wave.open(path) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
        if w.getnchannels() > 1:
            x = x.reshape(-1, w.getnchannels())[:, 0]
    return x


def vectors(path):
    x = np.pad(read_wav(path), N_FFT // 2)  # centred frames, zero padding (librosa >= 0.10 default)
    n = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None] + HOP * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * WIN, axis=1)) ** 2
    lm = 10.0 * np.log10(spec @ FB.T + np.finfo(np.float32).eps)  # [T,128]
    T = len(lm) - FRAMES + 1
    return np.concatenate([lm[t:t + T] for t in range(FRAMES)], 1).astype(np.float32)  # [T,640]


def _files(mtype):
    root = os.path.join(DATA, "dcase", mtype)
    tr = sorted(glob.glob(f"{root}/train/*.wav"))
    te = sorted(glob.glob(f"{root}/test/*.wav"))
    y = np.array([os.path.basename(p).startswith("anomaly") for p in te])
    ids = np.array([os.path.basename(p).split("_")[2] for p in te])
    return tr, te, y, ids


class AE:
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32) for a, b in zip(DIMS[:-1], DIMS[1:])]
        self.b = [np.zeros(b, np.float32) for b in DIMS[1:]]

    def forward(self, z, keep=False):
        acts, h = [z], z
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if i not in LINEAR:
                h = np.maximum(h, 0)
            acts.append(h)
        return (h, acts) if keep else h

    def fit(self, Z, epochs=30, batch=512, lr=1e-3, seed=0):
        rng = np.random.default_rng(seed)
        params = self.W + self.b
        m1 = [np.zeros_like(p) for p in params]
        m2 = [np.zeros_like(p) for p in params]
        t, hist = 0, []
        for ep in range(epochs):
            perm, tot = rng.permutation(len(Z)), 0.0
            for i in range(0, len(Z), batch):
                zb = Z[perm[i:i + batch]]
                out, acts = self.forward(zb, keep=True)
                g = 2 * (out - zb) / out.size
                tot += float(((out - zb) ** 2).mean()) * len(zb)
                gW, gb = [None] * len(self.W), [None] * len(self.W)
                for k in range(len(self.W) - 1, -1, -1):
                    gW[k], gb[k] = acts[k].T @ g, g.sum(0)
                    if k:
                        g = g @ self.W[k].T
                        if k - 1 not in LINEAR:
                            g = g * (acts[k] > 0)
                t += 1
                for j, (p, gr) in enumerate(zip(params, gW + gb)):
                    m1[j] = 0.9 * m1[j] + 0.1 * gr
                    m2[j] = 0.999 * m2[j] + 0.001 * gr * gr
                    p -= lr * (m1[j] / (1 - 0.9 ** t)) / (np.sqrt(m2[j] / (1 - 0.999 ** t)) + 1e-8)
            hist.append(tot / len(Z))
        return hist

    def to_onnx(self, path, mu, sd):
        """Standardisation folded in: input = raw 640-d log-mel vector, output = reconstruction in standardised space."""
        inits, nodes, h = [], [], "x"
        inits += [numpy_helper.from_array(mu.astype(np.float32), "mu"), numpy_helper.from_array((1 / sd).astype(np.float32), "inv_sd")]
        nodes += [helper.make_node("Sub", ["x", "mu"], ["xc"]), helper.make_node("Mul", ["xc", "inv_sd"], ["z"])]
        h = "z"
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            inits += [numpy_helper.from_array(W, f"W{i}"), numpy_helper.from_array(b, f"b{i}")]
            nodes += [helper.make_node("MatMul", [h, f"W{i}"], [f"m{i}"], name=f"mm{i}"), helper.make_node("Add", [f"m{i}", f"b{i}"], [f"a{i}"])]
            h = f"a{i}"
            if i not in LINEAR:
                nodes.append(helper.make_node("Relu", [h], [f"r{i}"]))
                h = f"r{i}"
        g = helper.make_graph(nodes, "dcase_ae", [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 640])],
                              [helper.make_tensor_value_info(h, TensorProto.FLOAT, ["N", 640])], inits)
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
        m.ir_version = 8
        onnx.save(m, path)
        return path


def run(types=DCASE_TYPES, epochs=100, stride=1, norm="dim"):
    res = {"method": "DCASE 2020 Task 2 autoencoder baseline (numpy re-implementation), INT8 via ONNX Runtime QDQ",
           "baseline_source": "DCASE 2020 Task 2 official baseline, development set", "types": {}}
    for mt in types:
        tr, te, y, ids = _files(mt)
        if not tr:
            continue
        V = np.concatenate([vectors(p)[::stride] for p in tr])
        if norm == "scalar":  # one mean/std for all 640 dims: keeps the baseline's raw-dB error weighting
            mu, sd = np.full(V.shape[1], V.mean(), np.float32), np.full(V.shape[1], V.std() + 1e-6, np.float32)
        else:
            mu, sd = V.mean(0), V.std(0) + 1e-6
        ae = AE()
        hist = ae.fit((V - mu) / sd, epochs=epochs)
        fp32 = ae.to_onnx(os.path.join(C.WORK, f"ae_{mt}_fp32.onnx"), mu, sd)
        int8 = os.path.join(C.WORK, f"ae_{mt}_int8.onnx")
        rng = np.random.default_rng(0)
        cal = V[rng.choice(len(V), 4096, replace=False)]
        qinfo = C.quantize(fp32, cal, int8, holdout=V[rng.choice(len(V), 1024, replace=False)], batch=512, op_types=("MatMul",),
                           exclude=(f"mm{len(DIMS) - 2}",))  # reconstruction head stays FP32: its error IS the score
        tests = [vectors(p) for p in te]
        r = {"n_train_clips": len(tr), "n_test_clips": len(te), "n_anomalous": int(y.sum()), "machine_ids": sorted(set(ids.tolist())),
             "train_loss_first_last": [hist[0], hist[-1]], "quantization": qinfo, "baseline_auc_pauc": BASELINE.get(mt)}
        for prec, path in [("fp32", fp32), ("int8", int8)]:
            s = C.session(path)
            scores = np.array([float((((s.run(None, {"x": v})[0]) - (v - mu) / sd) ** 2).mean()) for v in tests])
            per_id = {i: (C.auroc(y[ids == i], scores[ids == i]), C.pauc(y[ids == i], scores[ids == i])) for i in sorted(set(ids))}
            r[prec] = {"auc": float(np.mean([a for a, _ in per_id.values()])), "pauc": float(np.mean([p for _, p in per_id.values()])),
                       "per_id": {k: {"auc": a, "pauc": p} for k, (a, p) in per_id.items()}}
        x1 = tests[0][:309]
        r["latency_ms_per_10s_clip"] = {"fp32": C.latency_ms(fp32, x1, n=40), "int8": C.latency_ms(int8, x1, n=40)}
        r["model_bytes"] = {"fp32": C.model_bytes(fp32), "int8": C.model_bytes(int8)}
        res["types"][mt] = r
        print(f"  dcase {mt:12s} AUC fp32 {r['fp32']['auc']:.3f} int8 {r['int8']['auc']:.3f}  (baseline {BASELINE[mt][0] / 100:.3f})", flush=True)
    for p in ("fp32", "int8"):
        res[f"mean_auc_{p}"] = float(np.mean([v[p]["auc"] for v in res["types"].values()]))
        res[f"mean_pauc_{p}"] = float(np.mean([v[p]["pauc"] for v in res["types"].values()]))
    res["mean_auc_baseline"] = float(np.mean([BASELINE[t][0] / 100 for t in res["types"]]))
    res["mean_pauc_baseline"] = float(np.mean([BASELINE[t][1] / 100 for t in res["types"]]))
    return C.save("dcase", res)


if __name__ == "__main__":
    run()


def _spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def quant_ablation(types=DCASE_TYPES, n_check=60):
    """INT8 variants for the reconstruction-error detector, chosen WITHOUT anomaly labels.

    Criterion: rank agreement (Spearman) between FP32 and INT8 clip scores on normal training clips -- the only data an
    unsupervised deployment has. Test AUC is reported for every variant, but never used to choose."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    path = os.path.join(C.OUT, "dcase.json")
    res = json.load(open(path))
    for mt in types:
        if mt not in res["types"]:
            continue
        tr, te, y, ids = _files(mt)
        fp32 = os.path.join(C.WORK, f"ae_{mt}_fp32.onnx")
        m = onnx.load(fp32)
        init = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}
        mu, inv = init["mu"], init["inv_sd"]
        rng = np.random.default_rng(1)
        chk = [vectors(p) for p in rng.choice(tr, min(n_check, len(tr)), replace=False)]
        tests = [vectors(p) for p in te]
        V = np.concatenate(chk)
        last = f"mm{len(DIMS) - 2}"
        variants = {}
        for name, excl in [("static_all_but_head", (last,)), ("static_hidden_only", ("mm0", last))]:
            out = os.path.join(C.WORK, f"ae_{mt}_{name}.onnx")
            C.quantize(fp32, V[rng.choice(len(V), 4096, replace=False)], out, holdout=V[:1024], batch=512, op_types=("MatMul",), exclude=excl)
            variants[name] = out
        out = os.path.join(C.WORK, f"ae_{mt}_dynamic.onnx")
        quantize_dynamic(fp32, out, weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul"], nodes_to_exclude=[last])
        variants["dynamic_w8a8"] = out

        def scores(p, clips):
            s = C.session(p)
            return np.array([float(((s.run(None, {"x": v})[0] - (v - mu) * inv) ** 2).mean()) for v in clips])
        ref_chk = scores(fp32, chk)
        rows = {}
        for name, p in variants.items():
            sc = scores(p, tests)
            per_id = [C.auroc(y[ids == i], sc[ids == i]) for i in sorted(set(ids))]
            rows[name] = {"normal_rank_agreement": _spearman(ref_chk, scores(p, chk)), "test_auc": float(np.mean(per_id)),
                          "latency_ms_per_10s_clip": C.latency_ms(p, tests[0][:309], n=30)["p50"], "model_bytes": C.model_bytes(p)}
        best = max(rows, key=lambda k: rows[k]["normal_rank_agreement"])
        r = res["types"][mt]
        r["int8_variants"] = rows
        r["int8_selected"] = best
        r["int8_static_all_but_head_auc"] = r["int8"]["auc"]
        r["int8"]["auc"] = rows[best]["test_auc"]
        print(f"  dcase {mt:12s} " + "  ".join(f"{k}: agree {v['normal_rank_agreement']:.3f} auc {v['test_auc']:.3f}" for k, v in rows.items()) + f"  -> {best}", flush=True)
    for p in ("int8",):
        res[f"mean_auc_{p}"] = float(np.mean([v[p]["auc"] for v in res["types"].values()]))
    json.dump(res, open(path, "w"), indent=1)
    return res


# ---------------------------------------------------------------------------------------------------------------------
# Edge detector that beats the official baseline: per-machine-ID Gaussian on clip-level log-mel statistics.
# ---------------------------------------------------------------------------------------------------------------------
STATS = {"ms": ("mean", "std"), "msx": ("mean", "std", "max")}  # max catches short transients (valve clicks)


def clip_stats(lm, kind):
    """[clips, frames, 128] log-mel -> [clips, 128 * len(stats)] clip statistics."""
    f = {"mean": lm.mean(1), "std": lm.std(1), "max": lm.max(1)}
    return np.concatenate([f[k] for k in STATS[kind]], 1)


def gauss_fit(X, shrink=1e-2):
    """Mean + shrinkage-regularised precision matrix (the whole 'model' of one machine ID)."""
    mu, cov = X.mean(0), np.cov(X.T)
    cov += shrink * np.trace(cov) / len(cov) * np.eye(len(cov))
    return mu, np.linalg.inv(cov)


def mahalanobis(X, g):
    d = X - g[0]
    return np.einsum("ij,jk,ik->i", d, g[1], d)


class GaussDetector:
    """Two Mahalanobis detectors (mean+std; mean+std+max), each z-scored against out-of-fold scores of NORMAL training
    clips, fused by max. Every choice is label-free; nothing is tuned per machine type."""

    def __init__(self, train_lm, k=5, shrink=1e-2):
        self.parts = []
        idx = np.arange(len(train_lm))
        for kind in STATS:
            X = clip_stats(train_lm, kind)
            oof = np.zeros(len(X))
            for f in range(k):
                m = idx % k == f
                oof[m] = mahalanobis(X[m], gauss_fit(X[~m], shrink))
            lo = np.log(oof)
            self.parts.append((kind, gauss_fit(X, shrink), lo.mean(), lo.std()))

    def score(self, lm):
        return np.max([(np.log(mahalanobis(clip_stats(lm, kind), g)) - m) / s for kind, g, m, s in self.parts], 0)

    def nbytes(self):
        return int(sum(g[0].nbytes + g[1].nbytes for _, g, _, _ in self.parts))


def _logmel(paths):
    return np.stack([vectors(p)[:, :N_MELS] for p in paths]).astype(np.float64)


def run_gauss(types=DCASE_TYPES):
    import time
    res = {"method": "per-machine-ID Gaussian (Mahalanobis) on clip log-mel statistics, two detectors z-scored on normal "
                     "training clips and max-fused; no neural network, no anomaly labels used for any choice",
           "train_clips_per_type": None, "baseline_source": "DCASE 2020 Task 2 official baseline, development set", "types": {}}
    for mt in types:
        tr, te, y, ids = _files(mt)
        trid = np.array([os.path.basename(p).split("_")[2] for p in tr])
        conf = sorted(glob.glob(os.path.join(DATA, "dcase_confirm", mt, "test", "*.wav")))
        Ltr = _logmel(tr)
        dets = {i: GaussDetector(Ltr[trid == i]) for i in sorted(set(trid))}
        r = {"n_train_clips": len(tr), "baseline_auc_pauc": BASELINE[mt]}
        for split, paths in [("dev", te), ("confirm", conf)]:
            if not paths:
                continue
            L = _logmel(paths)
            yy = np.array([os.path.basename(p).startswith("anomaly") for p in paths])
            ii = np.array([os.path.basename(p).split("_")[2] for p in paths])
            per = {i: (C.auroc(yy[ii == i], dets[i].score(L[ii == i])), C.pauc(yy[ii == i], dets[i].score(L[ii == i])))
                   for i in sorted(set(ii))}
            r[split] = {"n_clips": len(paths), "auc": float(np.mean([a for a, _ in per.values()])),
                        "pauc": float(np.mean([p for _, p in per.values()])), "per_id": {k: {"auc": a, "pauc": p} for k, (a, p) in per.items()}}
        det = next(iter(dets.values()))
        t0 = time.perf_counter()
        for _ in range(200):
            det.score(Ltr[:1])
        r["score_ms_per_clip_after_logmel"] = (time.perf_counter() - t0) / 200 * 1e3
        r["model_bytes_per_machine_id"] = det.nbytes()
        res["types"][mt] = r
        res["train_clips_per_type"] = len(tr)
        print(f"  dcase-gauss {mt:12s} AUC dev {r['dev']['auc']:.3f} confirm {r.get('confirm', {}).get('auc', float('nan')):.3f} "
              f"(baseline {BASELINE[mt][0] / 100:.3f})", flush=True)
    for split in ("dev", "confirm"):
        if all(split in v for v in res["types"].values()):
            res[f"mean_auc_{split}"] = float(np.mean([v[split]["auc"] for v in res["types"].values()]))
            res[f"mean_pauc_{split}"] = float(np.mean([v[split]["pauc"] for v in res["types"].values()]))
            res[f"types_beating_baseline_auc_{split}"] = int(sum(v[split]["auc"] > BASELINE[t][0] / 100 for t, v in res["types"].items()))
    res["mean_auc_baseline"] = float(np.mean([BASELINE[t][0] / 100 for t in res["types"]]))
    res["mean_pauc_baseline"] = float(np.mean([BASELINE[t][1] / 100 for t in res["types"]]))
    return C.save("dcase_gauss", res)
