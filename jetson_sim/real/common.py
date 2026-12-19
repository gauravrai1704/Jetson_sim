"""Shared helpers for the real-data track: ONNX feature taps, INT8 static quantization, latency, metrics."""
import json
import os
import time

import numpy as np
import onnx
import onnx.version_converter
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static

from .fetch import DATA, ROOT

OUT = os.path.join(ROOT, "results", "real")
WORK = os.path.join(DATA, "_work")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".json"), "w") as f:
        json.dump(obj, f, indent=1)
    return obj


def tap(src, outputs, dst, batch_dynamic=True):
    """Copy an ONNX model exposing `outputs` (intermediate tensor names) as its only outputs; prune the rest."""
    m = onnx.load(src)
    del m.graph.output[:]
    for name in outputs:
        m.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    if batch_dynamic:
        for i in m.graph.input:
            i.type.tensor_type.shape.dim[0].ClearField("dim_value")
            i.type.tensor_type.shape.dim[0].dim_param = "N"
    # prune nodes not needed for the requested outputs
    need, keep = set(outputs), []
    for n in reversed(m.graph.node):
        if any(o in need for o in n.output):
            keep.append(n)
            need.update(n.input)
    del m.graph.node[:]
    m.graph.node.extend(reversed(keep))
    used = {i for n in m.graph.node for i in n.input}
    inits = [t for t in m.graph.initializer if t.name in used]
    del m.graph.initializer[:]
    m.graph.initializer.extend(inits)
    del m.graph.value_info[:]
    if max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx")) < 13:  # per-channel QDQ needs opset >= 13
        m = onnx.version_converter.convert_version(m, 13)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    onnx.save(m, dst)
    return dst


def session(path, threads=4):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def run(sess, x, batch=32):
    name = sess.get_inputs()[0].name
    outs = None
    for i in range(0, len(x), batch):
        r = sess.run(None, {name: x[i:i + batch]})
        outs = [[a] for a in r] if outs is None else [o + [a] for o, a in zip(outs, r)]
    return [np.concatenate(o) for o in outs]


class _Reader(CalibrationDataReader):
    def __init__(self, name, x, batch):
        self.it = iter([{name: x[i:i + batch]} for i in range(0, len(x), batch)])

    def get_next(self):
        return next(self.it, None)


def quantize(fp32_path, calib, dst, methods=("minmax", "percentile"), holdout=None, batch=8, op_types=("Conv", "MatMul", "Gemm"), exclude=()):
    """Static INT8 QDQ (per-channel weights, uint8 activations). Tries each calibration method and keeps the one whose
    outputs best match FP32 on `holdout` (cosine similarity) -- the same selection rule as the synthetic pipeline."""
    name = onnx.load(fp32_path, load_external_data=False).graph.input[0].name
    batch = min(batch, len(calib))
    calib = calib[: len(calib) // batch * batch]  # equal-sized batches (the histogram calibrators stack them)
    holdout = calib[: max(8, len(calib) // 4)] if holdout is None else holdout
    ref = run(session(fp32_path), holdout)
    scores = {}
    for m in methods:
        path = dst.replace(".onnx", f".{m}.onnx")
        quantize_static(fp32_path, path, _Reader(name, calib, batch), quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, op_types_to_quantize=list(op_types), nodes_to_exclude=list(exclude),
                        calibrate_method={"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile}[m],
                        extra_options={"CalibPercentile": 99.99} if m == "percentile" else {})
        got = run(session(path), holdout)
        scores[m] = float(np.mean([cosine(a, b) for a, b in zip(ref, got)]))
    best = max(scores, key=scores.get)
    os.replace(dst.replace(".onnx", f".{best}.onnx"), dst)
    for m in methods:
        p = dst.replace(".onnx", f".{m}.onnx")
        if os.path.exists(p):
            os.remove(p)
    return {"method": best, "feature_cosine_vs_fp32": scores, "fp32_nodes": list(exclude)}


def quantize_mixed(fp32_path, calib, dst, holdout=None, target=0.98, max_fp32=5, batch=8, op_types=("Conv", "Gemm"), method="minmax"):
    """INT8 with automatic mixed precision: per-layer sensitivity sweep (quantize one layer at a time, cosine vs FP32 on
    held-out calibration data), then keep the most sensitive layers in FP32 until the whole model reaches `target`.
    Label-free -- the same rule that kept conv0 in FP32 in the synthetic pipeline."""
    m = onnx.load(fp32_path, load_external_data=False)
    nodes = [n.name for n in m.graph.node if n.op_type in op_types]
    holdout = calib[: max(8, len(calib) // 4)] if holdout is None else holdout
    ref = run(session(fp32_path), holdout)
    name = m.graph.input[0].name
    batch = min(batch, len(calib))
    calib = calib[: len(calib) // batch * batch]

    def q(include, path):
        quantize_static(fp32_path, path, _Reader(name, calib, batch), quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, nodes_to_quantize=include,
                        calibrate_method={"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile}[method])
        return float(np.mean([cosine(a, b) for a, b in zip(ref, run(session(path), holdout))]))
    tmp = dst.replace(".onnx", ".tmp.onnx")
    single = {n: q([n], tmp) for n in nodes}
    keep_fp32, full = [], q(nodes, dst)
    trace = [full]
    for n in sorted(single, key=single.get):
        if full >= target or len(keep_fp32) >= max_fp32:
            break
        keep_fp32.append(n)
        full = q([x for x in nodes if x not in keep_fp32], dst)
        trace.append(full)
    if os.path.exists(tmp):
        os.remove(tmp)
    return {"method": method, "feature_cosine_vs_fp32": full, "cosine_trace": trace, "fp32_nodes": keep_fp32,
            "worst_single_layers": {n: single[n] for n in sorted(single, key=single.get)[:5]}, "n_quantizable": len(nodes)}


def cosine(a, b):
    a, b = a.reshape(len(a), -1).astype(np.float64), b.reshape(len(b), -1).astype(np.float64)
    return float(np.mean(np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)))


def latency_ms(path, x1, n=60, threads=4):
    """p50/p95 single-sample latency (batch 1) after warm-up."""
    s = session(path, threads)
    name = s.get_inputs()[0].name
    for _ in range(5):
        s.run(None, {name: x1})
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        s.run(None, {name: x1})
        t.append((time.perf_counter() - t0) * 1e3)
    return {"p50": float(np.percentile(t, 50)), "p95": float(np.percentile(t, 95))}


def model_bytes(path):
    m = onnx.load(path, load_external_data=False)
    return int(sum(t.ByteSize() for t in m.graph.initializer)) or os.path.getsize(path)


def auroc(y, s):
    """Rank-based ROC AUC (ties averaged)."""
    y, s = np.asarray(y).astype(bool), np.asarray(s, np.float64)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ss = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def pauc(y, s, max_fpr=0.1):
    """Partial AUC over FPR in [0, max_fpr] with McClish standardisation (0.5 = chance, 1 = perfect), i.e.
    sklearn.metrics.roc_auc_score(y, s, max_fpr=0.1) as called by the official DCASE 2020 Task 2 baseline."""
    y, s = np.asarray(y).astype(bool), np.asarray(s, np.float64)
    neg, pos = s[~y], s[y]
    thr = np.unique(np.concatenate([neg, pos]))[::-1]
    tpr = np.concatenate([[0.0], [(pos >= t).mean() for t in thr]])
    fpr = np.concatenate([[0.0], [(neg >= t).mean() for t in thr]])
    stop = np.searchsorted(fpr, max_fpr, side="right")
    x = np.append(fpr[:stop], max_fpr)
    yv = np.append(tpr[:stop], np.interp(max_fpr, fpr[stop - 1:stop + 1], tpr[stop - 1:stop + 1]))
    area = float(np.sum(np.diff(x) * (yv[1:] + yv[:-1]) / 2))
    lo, hi = 0.5 * max_fpr ** 2, max_fpr
    return 0.5 * (1 + (area - lo) / (hi - lo))


def train_linear(X, y, n_cls, l2=1e-3, epochs=300, lr=0.05, seed=0):
    """Multinomial logistic regression (full-batch Adam) on standardised features. Returns predict_proba function."""
    rng = np.random.default_rng(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    W = rng.normal(0, 0.01, (Z.shape[1], n_cls))
    b = np.zeros(n_cls)
    Y = np.eye(n_cls)[y]
    m1 = [np.zeros_like(W), np.zeros_like(b)]
    m2 = [np.zeros_like(W), np.zeros_like(b)]
    for t in range(1, epochs + 1):
        logits = Z @ W + b
        logits -= logits.max(1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / len(Z)
        grads = [Z.T @ G + l2 * W, G.sum(0)]
        for k, (p, g) in enumerate(zip([W, b], grads)):
            m1[k] = 0.9 * m1[k] + 0.1 * g
            m2[k] = 0.999 * m2[k] + 0.001 * g * g
            p -= lr * (m1[k] / (1 - 0.9 ** t)) / (np.sqrt(m2[k] / (1 - 0.999 ** t)) + 1e-8)

    def proba(Xn):
        lg = ((Xn - mu) / sd) @ W + b
        lg -= lg.max(1, keepdims=True)
        e = np.exp(lg)
        return e / e.sum(1, keepdims=True)
    return proba


def load_image(data, size=224, resize=256, crop=True):
    """PIL bytes/path -> ImageNet-normalised CHW float32 (resize shorter side + centre crop, or whole frame if crop=False)."""
    import io

    from PIL import Image
    im = Image.open(io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data).convert("RGB")
    if not crop:  # keep the whole field of view (CCTV: the event can be anywhere in the frame)
        x = np.asarray(im.resize((size, size), Image.BILINEAR), np.float32).transpose(2, 0, 1) / 255.0
        return (x - IMAGENET_MEAN) / IMAGENET_STD
    w, h = im.size
    s = resize / min(w, h)
    im = im.resize((max(resize, round(w * s)), max(resize, round(h * s))), Image.BILINEAR)
    w, h = im.size
    l, t = (w - size) // 2, (h - size) // 2
    x = np.asarray(im.crop((l, t, l + size, t + size)), np.float32).transpose(2, 0, 1) / 255.0
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def flop_share(path, nodes, x):
    """Share of Conv/Gemm/MatMul multiply-accumulates (at the input shape of x) carried by the named nodes."""
    import onnx
    from onnx import shape_inference
    m = onnx.load(path)
    inp = m.graph.input[0]
    for d, n in zip(inp.type.tensor_type.shape.dim, x.shape):
        d.ClearField("dim_param")
        d.dim_value = int(n)
    m = shape_inference.infer_shapes(m)
    shp = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(m.graph.value_info) + list(m.graph.output) + list(m.graph.input)}
    shp.update({t.name: list(t.dims) for t in m.graph.initializer})
    tot, part = 0, 0
    for nd in m.graph.node:
        if nd.op_type == "Conv":
            w, out = shp.get(nd.input[1]), shp.get(nd.output[0])
            f = int(np.prod(out)) * int(np.prod(w[1:])) if w and out else 0
        elif nd.op_type in ("Gemm", "MatMul"):
            a, out = shp.get(nd.input[0]), shp.get(nd.output[0])
            f = int(np.prod(out)) * int(a[-1]) if a and out else 0
        else:
            continue
        tot += f
        part += f if nd.name in nodes else 0
    return part / max(tot, 1)
