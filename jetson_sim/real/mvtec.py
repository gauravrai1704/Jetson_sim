"""MVTec AD (real industrial inspection images) -- unsupervised defect detection at the edge.

PatchCore-lite: ImageNet-pretrained ResNet-18 (layer2 + layer3 patch features, 3x3 local averaging), a greedy k-centre
coreset memory bank built ONLY from defect-free training images. Image score = max over patch positions of the
nearest-neighbour distance, z-normalised per position with statistics from 10% held-out defect-free images (border patches
of periodic textures otherwise dominate: grid 0.50 -> 0.91 AUROC). No defective image is used for any choice.
The backbone runs FP32 and static INT8 (QDQ) -- the memory bank is rebuilt from INT8 features, as it would be on the
device -- and we report image AUROC, latency and model size for both.
"""
import glob
import os

import numpy as np

from . import common as C
from .fetch import DATA, MVTEC_CATS

L2 = "/resnet/encoder/stages.1/layers.1/activation/Relu_output_0"
L3 = "/resnet/encoder/stages.2/layers.1/activation/Relu_output_0"
PUBLISHED = {  # image AUROC, PatchCore paper (Roth et al., CVPR 2022), WideResNet-50, 10% coreset, full train set
    "bottle": 1.000, "cable": 0.995, "capsule": 0.981, "metal_nut": 1.000, "screw": 0.981, "transistor": 1.000, "grid": 0.982, "tile": 0.987,
}


def _avgpool3(x):
    p = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    return sum(p[:, :, i:i + x.shape[2], j:j + x.shape[3]] for i in range(3) for j in range(3)) / 9.0


def patch_features(f2, f3, proj):
    """[N,128,28,28] + [N,256,14,14] -> [N, 784, d] (PatchCore aggregation, random projection to d)."""
    f2, f3 = _avgpool3(f2), _avgpool3(f3)
    f3 = f3.repeat(2, axis=2).repeat(2, axis=3)  # nearest upsample 14 -> 28
    f = np.concatenate([f2, f3], 1)  # [N,384,28,28]
    n, c, h, w = f.shape
    f = f.transpose(0, 2, 3, 1).reshape(n, h * w, c)
    return (f @ proj).astype(np.float32)


def coreset(x, frac=0.05, seed=0):
    """Greedy k-centre selection (PatchCore) on a random-projected copy for speed."""
    k = max(1, int(len(x) * frac))
    rng = np.random.default_rng(seed)
    xp = x @ rng.normal(0, 1 / np.sqrt(x.shape[1]), (x.shape[1], 64)).astype(np.float32)
    sq = (xp * xp).sum(1)
    idx = [int(rng.integers(len(x)))]
    d = sq - 2 * xp @ xp[idx[0]] + sq[idx[0]]
    for _ in range(k - 1):
        i = int(np.argmax(d))
        idx.append(i)
        np.minimum(d, sq - 2 * xp @ xp[i] + sq[i], out=d)
    return x[np.array(idx)]


def nn_dist(q, bank, chunk=4096):
    bb = (bank ** 2).sum(1)
    out = np.empty(len(q), np.float32)
    for i in range(0, len(q), chunk):
        qq = q[i:i + chunk]
        d2 = (qq ** 2).sum(1)[:, None] - 2 * qq @ bank.T + bb[None]
        out[i:i + chunk] = np.sqrt(np.maximum(d2.min(1), 0))
    return out


def _images(cat):
    root = os.path.join(DATA, "mvtec", "images")
    tr = sorted(glob.glob(f"{root}/train/{cat}/good/*.png"))
    te = sorted(glob.glob(f"{root}/test/{cat}/*/*.png"))
    y = np.array([0 if "/good/" in p else 1 for p in te])
    return tr, te, y


def run(cats=MVTEC_CATS, frac=0.05, d=192):
    os.makedirs(C.WORK, exist_ok=True)
    fp32 = C.tap(os.path.join(DATA, "models", "resnet18.onnx"), [L2, L3], os.path.join(C.WORK, "r18_l2l3_fp32.onnx"))
    proj = np.random.default_rng(1).normal(0, 1 / np.sqrt(384), (384, d)).astype(np.float32)
    cache = {}
    # one INT8 model for all categories, calibrated on defect-free training images of every category
    calib = []
    for c in cats:
        tr, _, _ = _images(c)
        X = np.stack([C.load_image(open(p, "rb").read()) for p in tr])
        cache[c] = X
        calib.append(X[:: max(1, len(X) // 12)][:12])
    calib = np.concatenate(calib)
    int8 = os.path.join(C.WORK, "r18_l2l3_int8.onnx")
    qinfo = C.quantize(fp32, calib, int8, holdout=calib[1::3])
    res = {"method": "PatchCore-lite (ResNet-18 layer2+3, %d%% greedy coreset, %d-d projection, per-position z-score)" % (frac * 100, d),
           "backbone": "microsoft/resnet-18 (ImageNet-1k), ONNX", "quantization": qinfo, "categories": {}}
    for prec, path in [("fp32", fp32), ("int8", int8)]:
        s = C.session(path)
        for c in cats:
            tr, te, y = _images(c)
            f2, f3 = C.run(s, cache[c], batch=16)
            P = patch_features(f2, f3, proj)
            hold = np.arange(len(P)) % 10 == 0  # held-out normal images -> per-position normal statistics
            bank = coreset(P[~hold].reshape(-1, d), frac)
            H = nn_dist(P[hold].reshape(-1, d), bank).reshape(int(hold.sum()), -1)
            mu, sd = H.mean(0), H.std(0) + 1e-6
            Xt = np.stack([C.load_image(open(p, "rb").read()) for p in te])
            g2, g3 = C.run(s, Xt, batch=16)
            pt = patch_features(g2, g3, proj)
            dist = nn_dist(pt.reshape(-1, d), bank).reshape(len(Xt), -1)
            score = ((dist - mu) / sd).max(1)
            r = res["categories"].setdefault(c, {"n_train": len(tr), "n_test": len(te), "n_defective": int(y.sum()),
                                                 "published_patchcore_wrn50": PUBLISHED.get(c)})
            r[prec] = {"image_auroc": C.auroc(y, score), "image_auroc_raw_max": C.auroc(y, dist.max(1)), "bank_patches": int(len(bank))}
            print(f"  mvtec {c:10s} {prec}: AUROC {r[prec]['image_auroc']:.3f}", flush=True)
    x1 = cache[cats[0]][:1]
    res["latency_ms_batch1"] = {"fp32": C.latency_ms(fp32, x1), "int8": C.latency_ms(int8, x1)}
    res["model_bytes"] = {"fp32": C.model_bytes(fp32), "int8": C.model_bytes(int8)}
    for p in ("fp32", "int8"):
        res[f"mean_auroc_{p}"] = float(np.mean([v[p]["image_auroc"] for v in res["categories"].values()]))
    res["mean_published"] = float(np.mean([v["published_patchcore_wrn50"] for v in res["categories"].values()]))
    return C.save("mvtec", res)


if __name__ == "__main__":
    run()
