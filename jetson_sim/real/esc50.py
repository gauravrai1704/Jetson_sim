"""ESC-50 (2,000 real environmental recordings, 50 classes) with Google's YAMNet (AudioSet-pretrained MobileNet).

YAMNet log-mel front-end re-implemented in numpy (16 kHz, 25 ms / 10 ms STFT magnitude, 64 HTK mel bands 125-7500 Hz,
log(x + 0.001), 0.96 s patches with 0.48 s hop) feeding the ONNX CNN. Most ESC-50 clips are padded with digital
silence; patches far below the clip's loudest one are dropped, a linear probe is trained on patch embeddings and a clip is
labelled by its mean patch log-probability (official 5-fold CV, threshold chosen by nested CV). The CNN runs FP32 and static INT8 (QDQ); the probe is
trained on FP32 embeddings and applied unchanged to INT8 embeddings.
"""
import glob
import io
import os
import wave

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from . import common as C
from .fetch import DATA

SR, WIN, HOP, NFFT, MELS, PATCH, PHOP = 16000, 400, 160, 512, 64, 96, 48
YAMNET = os.path.join(DATA, "models", "yamnet", "yamnet-onnx-float", "yamnet_onnx", "yamnet.onnx")
GAPS = (1.0, 2.0, 3.0)  # candidate silence thresholds (log units), selected by nested CV
SAFETY = ["siren", "clock_alarm", "glass_breaking", "crackling_fire", "chainsaw", "hand_saw", "engine", "door_wood_knock"]


def _mel_matrix():
    """tf.signal.linear_to_mel_weight_matrix (HTK mel, triangles in mel space, DC bin zeroed)."""
    hz2mel = lambda f: 1127.0 * np.log1p(np.asarray(f, np.float64) / 700.0)  # noqa: E731
    bins = NFFT // 2 + 1
    spec_mel = hz2mel(np.linspace(0, SR / 2, bins))[1:]
    edges = np.linspace(hz2mel(125.0), hz2mel(7500.0), MELS + 2)
    lo, ce, hi = edges[:-2], edges[1:-1], edges[2:]
    w = np.maximum(0, np.minimum((spec_mel[:, None] - lo) / (ce - lo), (hi - spec_mel[:, None]) / (hi - ce)))
    return np.pad(w, ((1, 0), (0, 0))).astype(np.float32)  # [257, 64]


MEL = _mel_matrix()
HANN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / WIN)).astype(np.float32)  # periodic Hann


def patches(x):
    """waveform (16 kHz) -> [P, 1, 96, 64] YAMNet log-mel patches."""
    need = (PATCH - 1) * HOP + WIN
    if len(x) < need:
        x = np.pad(x, (0, need - len(x)))
    n = 1 + (len(x) - WIN) // HOP
    fr = x[np.arange(WIN)[None] + HOP * np.arange(n)[:, None]] * HANN
    lm = np.log(np.abs(np.fft.rfft(fr, NFFT, axis=1)) @ MEL + 0.001).astype(np.float32)
    starts = range(0, max(1, len(lm) - PATCH + 1), PHOP)
    return np.stack([lm[s:s + PATCH] for s in starts])[:, None]


def load():
    rows = []
    for f in sorted(glob.glob(os.path.join(DATA, "esc50", "data", "*.parquet"))):
        rows.append(pd.read_parquet(f))
    d = pd.concat(rows).sort_values("filename").reset_index(drop=True)
    wav = []
    for a in d["audio"]:
        with wave.open(io.BytesIO(a["bytes"])) as w:
            sr = w.getframerate()
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
        wav.append(resample_poly(x, SR, sr).astype(np.float32) if sr != SR else x)
    return d, wav


def probe_cv(emb, energy, y, folds):
    """Official 5-fold CV of the patch-level probe. emb: {precision: [per-clip patch embeddings]}; the probe is trained on
    "fp32" embeddings and applied unchanged to every precision. The silence threshold is chosen by nested CV."""
    clip = np.concatenate([np.full(len(e), i) for i, e in enumerate(emb["fp32"])])
    flat = {k: np.concatenate(v) for k, v in emb.items()}

    def keep(gap):  # drop near-silent padding: patches more than `gap` log units below the clip's loudest patch
        return np.concatenate([en >= en.max() - gap for en in energy])

    def fit(clips, gap):
        m = keep(gap) & np.isin(clip, clips)
        return C.train_linear(flat["fp32"][m], y[clip[m]], 50, l2=1e-2, epochs=300), keep(gap)

    def predict(head, m, clips, prec):
        lp = np.log(head(flat[prec]) + 1e-9)
        return np.array([lp[(clip == i) & m].mean(0).argmax() for i in clips])

    pred, chosen = {k: np.zeros(len(y), int) for k in emb}, {}
    for f in sorted(set(folds)):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        v = f % 5 + 1  # nested: the threshold is chosen on one TRAINING fold, never on the test fold
        inner, val = np.where((folds != f) & (folds != v))[0], np.where(folds == v)[0]
        gap = max(GAPS, key=lambda g: float((predict(*fit(inner, g), val, "fp32") == y[val]).mean()))
        chosen[int(f)] = gap
        head, m = fit(tr, gap)
        for prec in pred:
            pred[prec][te] = predict(head, m, te, prec)
    return pred, chosen


def fold_acc(pred, y, folds):
    return float(np.mean([(pred[folds == f] == y[folds == f]).mean() for f in sorted(set(folds))]))


def run():
    d, wav = load()
    P = [patches(x) for x in wav]
    fp32 = C.tap(YAMNET, ["view", "class_scores"], os.path.join(C.WORK, "yamnet_fp32.onnx"))
    int8 = os.path.join(C.WORK, "yamnet_int8.onnx")
    rng = np.random.default_rng(0)
    allp = np.concatenate(P)
    # plain INT8 collapses here (3 deep MobileNet layers with 20-120x channel-range imbalance) -> automatic mixed precision
    qinfo = C.quantize_mixed(fp32, allp[rng.choice(len(allp), 256, replace=False)], int8, holdout=allp[rng.choice(len(allp), 128, replace=False)],
                           target=0.99, max_fp32=10)
    qinfo["fp32_flop_share"] = C.flop_share(fp32, qinfo["fp32_nodes"], P[0][:1])
    labels = [ln.strip() for ln in open(os.path.join(os.path.dirname(os.path.dirname(YAMNET)), "labels.txt"))]
    emb, clipemb, top = {}, {}, {}
    for prec, path in [("fp32", fp32), ("int8", int8)]:
        s = C.session(path)
        E, M, T = [], [], []
        for p in P:
            e, sc = C.run(s, p, batch=16)
            E.append(e)
            M.append(np.concatenate([e.mean(0), e.max(0)]))
            T.append(labels[int(sc.mean(0).argmax())])
        emb[prec], clipemb[prec], top[prec] = E, np.stack(M), T
    energy = [p.reshape(len(p), -1).mean(1) for p in P]
    y, folds, cats = d["target"].to_numpy(), d["fold"].to_numpy(), d.groupby("target")["category"].first().to_dict()
    pred, chosen = probe_cv(emb, energy, y, folds)
    old = np.zeros(len(y), int)
    for f in sorted(set(folds)):
        tr, te = folds != f, folds == f
        old[te] = C.train_linear(clipemb["fp32"][tr], y[tr], 50, l2=1e-2, epochs=400)(clipemb["fp32"][te]).argmax(1)
    res = {"method": "YAMNet (AudioSet) patch embeddings, near-silent padding dropped, patch-level linear probe with mean "
                     "log-probability over the clip; official 5-fold CV, silence threshold chosen by nested CV",
           "quantization": qinfo, "n_clips": len(y), "human_accuracy_reference": 0.813, "piczak_cnn_baseline": 0.645,
           "silence_gap_chosen_per_fold": chosen,
           "previous_method_clip_meanmax_probe_fp32_acc": fold_acc(old, y, folds)}
    for prec in pred:
        acc_f = [float((pred[prec][folds == f] == y[folds == f]).mean()) for f in sorted(set(folds))]
        res[prec] = {"acc": fold_acc(pred[prec], y, folds), "acc_per_fold": acc_f,
                     "safety_class_recall": {c: float((pred[prec][y == t] == t).mean()) for t, c in cats.items() if c in SAFETY}}
    res["int8_fp32_agreement"] = float((pred["int8"] == pred["fp32"]).mean())
    siren = d["category"] == "siren"
    res["zero_shot_siren_top_label"] = {k: {str(a): int(b) for a, b in pd.Series(np.array(top[k])[siren.to_numpy()]).value_counts().head(3).items()} for k in top}
    res["latency_ms_per_0.96s_patch"] = {"fp32": C.latency_ms(fp32, P[0][:1]), "int8": C.latency_ms(int8, P[0][:1])}
    res["model_bytes"] = {"fp32": C.model_bytes(fp32), "int8": C.model_bytes(int8)}
    print(f"  esc50: acc fp32 {res['fp32']['acc']:.3f} int8 {res['int8']['acc']:.3f} agreement {res['int8_fp32_agreement']:.3f}", flush=True)
    return C.save("esc50", res)


if __name__ == "__main__":
    run()


def plain_int8_check():
    """Record what plain (all-layer) INT8 does to YAMNet, for the mixed-precision comparison in results/real/esc50.json."""
    import json
    d, wav = load()
    P = [patches(x) for x in wav]
    fp32 = os.path.join(C.WORK, "yamnet_fp32.onnx")
    plain = os.path.join(C.WORK, "yamnet_int8_plain.onnx")
    rng = np.random.default_rng(0)
    allp = np.concatenate(P)
    info = C.quantize(fp32, allp[rng.choice(len(allp), 256, replace=False)], plain, methods=("minmax",),
                      holdout=allp[rng.choice(len(allp), 128, replace=False)], op_types=("Conv", "Gemm"))
    emb = {}
    for prec, path in [("fp32", fp32), ("plain", plain)]:
        s = C.session(path)
        emb[prec] = [C.run(s, p, batch=16)[0] for p in P]
    y, folds = d["target"].to_numpy(), d["fold"].to_numpy()
    pred, _ = probe_cv(emb, [p.reshape(len(p), -1).mean(1) for p in P], y, folds)
    acc = fold_acc(pred["plain"], y, folds)
    path = os.path.join(C.OUT, "esc50.json")
    res = json.load(open(path))
    res["plain_int8_all_layers"] = {"acc": acc, "feature_cosine_vs_fp32": info["feature_cosine_vs_fp32"]["minmax"]}
    json.dump(res, open(path, "w"), indent=1)
    print(f"  esc50 plain INT8 (all layers): acc {acc:.3f}", flush=True)
    return res
