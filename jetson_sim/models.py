"""Build, train and quantize the edge pre-analysis networks -- with nothing but numpy + ONNX.

Design choice (deliberate, explained in the report): the convolutional trunk is a fixed
random-feature CNN (He-initialised, seeded; first layer partly hand-crafted edge/motion
filters) and only the classifier head is trained (softmax regression on GAP+GMP features).
This keeps the toolchain dependency-free (no PyTorch on the Jetson), fully deterministic,
and the exported graph is a plain Conv/Relu/Pool/Gemm ONNX that TensorRT, ONNX Runtime
and the DLA all accept. Any real ONNX model can be swapped in via `bench --video-model`.

Outputs (in models/):
  video_fp32.onnx, video_int8.onnx (QDQ, per-channel), audio_fp32.onnx, audio_int8.onnx,
  models.json (FLOPs, params, sizes, training metrics)
"""
from __future__ import annotations

import contextlib
import io
import json
import os
from dataclasses import dataclass

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from . import preprocess as pp
from .synth import AUDIO_CLASSES, VIDEO_CLASSES, make_audio_clips, make_video_clips

OPSET = 17


@dataclass
class ConvSpec:
    cin: int
    cout: int
    k: int = 3
    stride: int = 1
    pool: bool = False  # 2x2 max-pool after ReLU


VIDEO_ARCH = [ConvSpec(3, 24, 3, 2), ConvSpec(24, 48, 3, 1), ConvSpec(48, 64, 3, 2),
              ConvSpec(64, 96, 3, 2), ConvSpec(96, 128, 3, 1)]
AUDIO_ARCH = [ConvSpec(1, 16, 3, 1, True), ConvSpec(16, 32, 3, 1, True), ConvSpec(32, 64, 3, 1)]


def _first_layer_bank(cin: int, cout: int, rng) -> np.ndarray:
    """Hand-crafted 3x3 filters (identity, Sobel x/y, Laplacian) per input channel, rest random."""
    bank = [np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]]), np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 4,
            np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]) / 4, np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]]) / 4]
    w = rng.normal(0, np.sqrt(2 / (cin * 9)), (cout, cin, 3, 3))
    i = 0
    for c in range(cin):
        for f in bank:
            if i < cout:
                w[i] = 0
                w[i, c] = f
                i += 1
    return w.astype(np.float32)


def _trunk(arch, in_shape, seed, name):
    """Return (nodes, initializers, feat_name, feat_dim, flops, params)."""
    rng = np.random.default_rng(seed)
    nodes, inits = [], []
    x, (c, h, w) = "input", in_shape
    flops = params = 0
    for li, s in enumerate(arch):
        W = _first_layer_bank(s.cin, s.cout, rng) if li == 0 else \
            rng.normal(0, np.sqrt(2 / (s.cin * s.k * s.k)), (s.cout, s.cin, s.k, s.k)).astype(np.float32)
        B = np.full(s.cout, 0.01, np.float32)
        inits += [numpy_helper.from_array(W, f"{name}_w{li}"), numpy_helper.from_array(B, f"{name}_b{li}")]
        p = s.k // 2
        nodes.append(helper.make_node("Conv", [x, f"{name}_w{li}", f"{name}_b{li}"], [f"c{li}"], name=f"conv{li}",
                                      kernel_shape=[s.k, s.k], strides=[s.stride] * 2, pads=[p] * 4))
        nodes.append(helper.make_node("Relu", [f"c{li}"], [f"r{li}"]))
        h, w = (h + 2 * p - s.k) // s.stride + 1, (w + 2 * p - s.k) // s.stride + 1
        flops += 2 * h * w * s.cout * s.cin * s.k * s.k
        params += W.size + B.size
        x = f"r{li}"
        if s.pool:
            nodes.append(helper.make_node("MaxPool", [x], [f"p{li}"], kernel_shape=[2, 2], strides=[2, 2]))
            x, h, w = f"p{li}", h // 2, w // 2
        c = s.cout
    # spatial 2x2 grid average pooling (keeps coarse "where") + global max pooling (small bright events)
    kh, kw = h // 2, w // 2
    nodes += [helper.make_node("AveragePool", [x], ["grid"], kernel_shape=[kh, kw], strides=[kh, kw]),
              helper.make_node("Flatten", ["grid"], ["gridf"], axis=1),
              helper.make_node("GlobalMaxPool", [x], ["gmp"]), helper.make_node("Flatten", ["gmp"], ["gmpf"], axis=1),
              # skip branch: global max/avg of the first-layer (edge/Laplacian/motion) filter responses
              helper.make_node("GlobalMaxPool", ["r0"], ["s_max"]), helper.make_node("Flatten", ["s_max"], ["s_maxf"], axis=1),
              helper.make_node("GlobalAveragePool", ["r0"], ["s_avg"]), helper.make_node("Flatten", ["s_avg"], ["s_avgf"], axis=1),
              helper.make_node("Concat", ["gridf", "gmpf", "s_maxf", "s_avgf"], ["feat"], axis=1)]
    return nodes, inits, "feat", 5 * c + 2 * arch[0].cout, flops, params


def _model(nodes, inits, in_shape, outputs):
    graph = helper.make_graph(nodes, "edge_preanalysis", [helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, ["N", *in_shape])], outputs, inits)
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)], producer_name="jetson_sim")
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m


def _session(model_or_path, threads=0):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.log_severity_level = 3
    src = model_or_path.SerializeToString() if isinstance(model_or_path, onnx.ModelProto) else model_or_path
    return ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])


def _run_batched(sess, X, bs=64):
    name = sess.get_inputs()[0].name
    return np.concatenate([sess.run(None, {name: X[i:i + bs]})[0] for i in range(0, len(X), bs)])


def train_softmax(F, y, n_cls, l2=1e-2, iters=600, lr=0.5, seed=0):
    """Full-batch softmax regression with Adam. Returns (W[n_feat,n_cls], b, mu, sd)."""
    mu, sd = F.mean(0), F.std(0) + 1e-6
    Z = (F - mu) / sd
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.01, (Z.shape[1], n_cls)).astype(np.float64)
    b = np.zeros(n_cls)
    Y = np.eye(n_cls)[y]
    mW = vW = mb = vb = 0
    for it in range(1, iters + 1):
        L = Z @ W + b
        L -= L.max(1, keepdims=True)
        P = np.exp(L)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / len(Z)
        gW, gb = Z.T @ G + l2 * W, G.sum(0)
        mW, vW = 0.9 * mW + 0.1 * gW, 0.999 * vW + 0.001 * gW ** 2
        mb, vb = 0.9 * mb + 0.1 * gb, 0.999 * vb + 0.001 * gb ** 2
        a = lr * 0.1 * np.sqrt(1 - 0.999 ** it) / (1 - 0.9 ** it)
        W -= a * mW / (np.sqrt(vW) + 1e-8)
        b -= a * mb / (np.sqrt(vb) + 1e-8)
    return W, b, mu, sd


def _with_head(nodes, inits, feat, W, b, mu, sd):
    Wf = (W / sd[:, None]).astype(np.float32)          # fold standardisation into Gemm
    bf = (b - (mu / sd) @ W).astype(np.float32)
    inits = inits + [numpy_helper.from_array(Wf, "head_w"), numpy_helper.from_array(bf, "head_b")]
    nodes = nodes + [helper.make_node("Gemm", [feat, "head_w", "head_b"], ["logits"]),
                     helper.make_node("Softmax", ["logits"], ["probs"], axis=1)]
    return nodes, inits


class _Reader:
    """ONNX Runtime calibration data reader."""

    def __init__(self, X, bs=16):
        self.it = iter([{"input": X[i:i + bs]} for i in range(0, len(X), bs)])

    def get_next(self):
        return next(self.it, None)


CALIB_METHODS = ("minmax", "percentile", "entropy")


def quantize_int8(fp32_path, int8_path, calib_X, method="percentile", exclude=()):
    """Static post-training quantization to QDQ ONNX (the format TensorRT consumes for explicit INT8).

    Only the conv trunk is quantized; the pooled-feature classifier head stays FP32 (mixed precision).
    """
    import logging
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    logging.getLogger().setLevel(logging.ERROR)
    cm = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
          "entropy": CalibrationMethod.Entropy}[method]
    extra = {"ActivationSymmetric": False, "WeightSymmetric": True}
    if method == "percentile":
        extra["CalibPercentile"] = 99.99
    quantize_static(fp32_path, int8_path, _Reader(calib_X), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=cm, op_types_to_quantize=["Conv", "MaxPool"], extra_options=extra,
                    nodes_to_exclude=list(exclude))


# ----------------------------------------------------------------------------- datasets
def degrade_video(clip, rng):
    """Random sensor degradation used as training augmentation (gain 0.35-1.1, noise 0-14)."""
    f = clip.astype(np.float32) * rng.uniform(0.35, 1.1) + rng.normal(0, rng.uniform(0, 14), clip.shape)
    return np.clip(f, 0, 255).astype(np.uint8)


def video_dataset(n_per_class, seed, clip_len=24, stride=3, augment=0.0):
    clips, labels = make_video_clips(n_per_class, clip_len, seed)
    rng = np.random.default_rng(seed + 99)
    X, y = [], []
    for c, lab in zip(clips, labels):
        if augment and rng.random() < augment:
            c = degrade_video(c, rng)
        w = pp.clip_windows(c, stride)
        X.append(w)
        y += [lab] * len(w)
    return np.concatenate(X), np.array(y)


def audio_dataset(n_per_class, seed, augment=0.0):
    x, y = make_audio_clips(n_per_class, seed)
    if augment:
        from .bench import stress_audio
        rng = np.random.default_rng(seed + 99)
        x = np.stack([stress_audio(a, rng, rng.uniform(-3, 15)) if rng.random() < augment else a for a in x])
    return pp.logmel(x), y


def _acc(P, y):
    return float((P.argmax(1) == y).mean())


def build_all(out_dir="models", seed=7, n_video=120, n_audio=120, augment=0.5, verbose=True):
    os.makedirs(out_dir, exist_ok=True)
    meta = {}
    log = print if verbose else (lambda *a, **k: None)
    specs = [
        ("video", VIDEO_ARCH, (3, pp.IN_HW, pp.IN_HW), VIDEO_CLASSES, lambda s, n, a=0.0: video_dataset(n, s, augment=a), n_video),
        ("audio", AUDIO_ARCH, (1, pp.N_MELS, pp.N_FRAMES), AUDIO_CLASSES, lambda s, n, a=0.0: audio_dataset(n, s, augment=a), n_audio),
    ]
    for name, arch, shape, classes, data_fn, n in specs:
        log(f"[{name}] generating synthetic training data ...")
        Xtr, ytr = data_fn(seed, n, augment)
        Xva, yva = data_fn(seed + 1, max(8, n // 4))   # held-out seeds
        nodes, inits, feat, fdim, flops, params = _trunk(arch, shape, seed + (0 if name == "video" else 1), name)
        fx = _session(_model(nodes, inits, shape, [helper.make_tensor_value_info(feat, TensorProto.FLOAT, ["N", fdim])]))
        log(f"[{name}] extracting trunk features for {len(Xtr)} windows ...")
        Ftr = _run_batched(fx, Xtr)
        W, b, mu, sd = train_softmax(Ftr.astype(np.float64), ytr, len(classes))
        hn, hi = _with_head(nodes, inits, feat, W, b, mu, sd)
        m = _model(hn, hi, shape, [helper.make_tensor_value_info("probs", TensorProto.FLOAT, ["N", len(classes)])])
        # give the Softmax node a stable name so we can exclude it from quantization
        m.graph.node[-1].name = "/softmax"
        fp32 = os.path.join(out_dir, f"{name}_fp32.onnx")
        int8 = os.path.join(out_dir, f"{name}_int8.onnx")
        onnx.save(m, fp32)
        rng = np.random.default_rng(seed)
        calib = Xtr[rng.choice(len(Xtr), size=min(256, len(Xtr)), replace=False)]
        s32 = _session(fp32)
        P32 = _run_batched(s32, Xva)
        ablation = {}
        for method in CALIB_METHODS:  # calibration ablation -> keep the best by validation agreement
            path = os.path.join(out_dir, f"_{name}_int8_{method}.onnx")
            with contextlib.redirect_stdout(io.StringIO()):
                quantize_int8(fp32, path, calib, method)
            Pm = _run_batched(_session(path), Xva)
            ablation[method] = {"val_acc": _acc(Pm, yva), "agreement": float((Pm.argmax(1) == P32.argmax(1)).mean())}
            log(f"[{name}] INT8 calibration {method:10s}: val acc {ablation[method]['val_acc']:.3f} "
                f"agreement with FP32 {ablation[method]['agreement']:.3f}")
        best = max(CALIB_METHODS, key=lambda m: (ablation[m]["agreement"], ablation[m]["val_acc"]))
        os.replace(os.path.join(out_dir, f"_{name}_int8_{best}.onnx"), int8)
        for m in CALIB_METHODS:
            if m != best:
                os.remove(os.path.join(out_dir, f"_{name}_int8_{m}.onnx"))
        # per-layer sensitivity: keep one conv in FP32 at a time; adopt mixed precision if it buys >= 1 pt
        sens, base_agree = {}, ablation[best]["agreement"]
        tmp = os.path.join(out_dir, f"_{name}_sens.onnx")
        for li in range(len(arch)):
            with contextlib.redirect_stdout(io.StringIO()):
                quantize_int8(fp32, tmp, calib, best, exclude=[f"conv{li}"])
            Pm = _run_batched(_session(tmp), Xva)
            sens[f"conv{li}"] = {"agreement_if_fp32": float((Pm.argmax(1) == P32.argmax(1)).mean()), "val_acc": _acc(Pm, yva)}
        top = max(sens, key=lambda k: sens[k]["agreement_if_fp32"])
        fp32_layers = []
        if sens[top]["agreement_if_fp32"] - base_agree >= 0.01:
            fp32_layers = [top]
            with contextlib.redirect_stdout(io.StringIO()):
                quantize_int8(fp32, int8, calib, best, exclude=fp32_layers)
        os.remove(tmp)
        log(f"[{name}] layer sensitivity (agreement if kept FP32): "
            + ", ".join(f"{k}={v['agreement_if_fp32']:.3f}" for k, v in sens.items())
            + f" -> FP32 layers: {fp32_layers or 'none'}")
        s8 = _session(int8)
        P8 = _run_batched(s8, Xva)
        meta[name] = {
            "classes": classes, "input_shape": list(shape), "flops_per_inference": int(flops + 2 * fdim * len(classes)),
            "gflops": round((flops + 2 * fdim * len(classes)) / 1e9, 4), "params": int(params + fdim * len(classes) + len(classes)),
            "fp32_bytes": os.path.getsize(fp32), "int8_bytes": os.path.getsize(int8),
            "train_windows": int(len(Xtr)), "val_windows": int(len(Xva)),
            "train_acc_fp32": _acc(_run_batched(s32, Xtr), ytr), "val_acc_fp32": _acc(P32, yva), "val_acc_int8": _acc(P8, yva),
            "seed": seed, "augment": augment, "agc": pp.AGC, "calibration": best, "calibration_ablation": ablation,
            "layer_sensitivity": sens, "fp32_layers": fp32_layers,
        }
        log(f"[{name}] val acc FP32={meta[name]['val_acc_fp32']:.3f} INT8={meta[name]['val_acc_int8']:.3f} "
            f"| {meta[name]['gflops']} GFLOP/inf | {meta[name]['fp32_bytes'] / 1e3:.0f} kB -> {meta[name]['int8_bytes'] / 1e3:.0f} kB")
    with open(os.path.join(out_dir, "models.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta
