"""D-Fire (real fire & smoke images, CC0) -- fire/smoke pre-analysis with a pretrained INT8 backbone.

ImageNet ResNet-18 global features (whole frame, no crop) + a 4-way softmax head (none / smoke / fire / smoke+fire)
trained on a class-stratified sample of the official train split (750 per class where available); evaluated on the full official test split (4,306 images).
The head is trained on FP32 features and deployed unchanged on top of the INT8 backbone, which is what happens on a
device after quantization -- so the INT8 numbers include quantization drift.
"""
import glob
import io
import os

import numpy as np
import pandas as pd

from . import common as C
from .fetch import DATA

POOL = "/resnet/pooler/GlobalAveragePool_output_0"
CLASSES = ["none", "smoke", "fire", "smoke+fire"]


def _labels(txt):
    cls = {ln.split()[0] for ln in txt.strip().splitlines() if ln.strip()}
    return ("0" in cls) * 1 + ("1" in cls) * 2  # 0 none, 1 smoke, 2 fire, 3 both


def _load(split, per_class=None, seed=0):
    """All images of a split, or a class-stratified random sample of up to `per_class` images per class
    (the train parquet files are sorted by source, so the first rows are almost all 'none')."""
    files = sorted(glob.glob(os.path.join(DATA, "dfire", "data", f"{split}-*.parquet")))
    labs = [np.array([_labels(t) for t in pd.read_parquet(f, columns=["label"])["label"]]) for f in files]
    allc = np.concatenate(labs)
    keep = np.ones(len(allc), bool)
    if per_class:
        rng, keep = np.random.default_rng(seed), np.zeros(len(allc), bool)
        for c in range(4):
            idx = np.flatnonzero(allc == c)
            keep[rng.choice(idx, min(per_class, len(idx)), replace=False)] = True
    X, y, off = [], [], 0
    for f, lab in zip(files, labs):
        k = keep[off:off + len(lab)]
        off += len(lab)
        if k.any():
            d = pd.read_parquet(f, columns=["image"])
            X += [C.load_image(d["image"].iloc[i]["bytes"], crop=False) for i in np.flatnonzero(k)]
            y += lab[k].tolist()
    return np.stack(X), np.array(y)


def _f1(y, p):
    tp, fp, fn = (y & p).sum(), (~y & p).sum(), (y & ~p).sum()
    return float(2 * tp / max(1, 2 * tp + fp + fn))


def run(per_class=750):
    fp32 = C.tap(os.path.join(DATA, "models", "resnet18.onnx"), [POOL], os.path.join(C.WORK, "r18_pool_fp32.onnx"))
    Xtr, ytr = _load("train", per_class)
    Xte, yte = _load("test")
    print(f"  dfire: train {len(Xtr)} test {len(Xte)}", flush=True)
    int8 = os.path.join(C.WORK, "r18_pool_int8.onnx")
    rng = np.random.default_rng(0)
    cal = rng.permutation(len(Xtr))
    qinfo = C.quantize(fp32, Xtr[cal[:64]], int8, holdout=Xtr[cal[64:128]])
    Ftr = C.run(C.session(fp32), Xtr)[0].reshape(len(Xtr), -1)
    head = C.train_linear(Ftr, ytr, 4, l2=1e-2, epochs=400)
    res = {"method": "ResNet-18 (ImageNet) global features + 4-way softmax head", "quantization": qinfo,
           "n_train": int(len(Xtr)), "n_test": int(len(Xte)), "test_class_counts": {c: int((yte == i).sum()) for i, c in enumerate(CLASSES)}}
    for prec, path in [("fp32", fp32), ("int8", int8)]:
        P = head(C.run(C.session(path), Xte)[0].reshape(len(Xte), -1))
        pred = P.argmax(1)
        p_smoke, p_fire = P[:, 1] + P[:, 3], P[:, 2] + P[:, 3]
        ys, yf = (yte == 1) | (yte == 3), (yte == 2) | (yte == 3)
        res[prec] = {"acc_4way": float((pred == yte).mean()),
                     "fire": {"auroc": C.auroc(yf, p_fire), "f1": _f1(yf, p_fire > 0.5), "recall": float((p_fire > 0.5)[yf].mean())},
                     "smoke": {"auroc": C.auroc(ys, p_smoke), "f1": _f1(ys, p_smoke > 0.5), "recall": float((p_smoke > 0.5)[ys].mean())},
                     "any_alarm": {"auroc": C.auroc(yte > 0, 1 - P[:, 0]), "false_alarm_rate": float((pred > 0)[yte == 0].mean()),
                                   "recall": float((pred > 0)[yte > 0].mean())},
                     "confusion": [[int(((yte == a) & (pred == b)).sum()) for b in range(4)] for a in range(4)]}
        if prec == "fp32":
            pred32 = pred
        else:
            res["int8_fp32_agreement"] = float((pred == pred32).mean())
        print(f"  dfire {prec}: acc {res[prec]['acc_4way']:.3f} fire AUROC {res[prec]['fire']['auroc']:.3f} smoke AUROC {res[prec]['smoke']['auroc']:.3f}", flush=True)
    res["latency_ms_batch1"] = {"fp32": C.latency_ms(fp32, Xte[:1]), "int8": C.latency_ms(int8, Xte[:1])}
    res["model_bytes"] = {"fp32": C.model_bytes(fp32), "int8": C.model_bytes(int8)}
    return C.save("dfire", res)


if __name__ == "__main__":
    run()
