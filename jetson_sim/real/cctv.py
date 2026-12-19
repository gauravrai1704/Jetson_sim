"""Real industrial CCTV (IndustrialDetectionStaticCameras, MIT): 5 static factory cameras, 6,485 annotated frames with
people, wheelbarrows and loads, each labelled moving or static.

(A) Motion gate on real footage: is "frame difference" a safe way to skip CNN work? The threshold is fitted on four
    videos (>= 95% of frames with a moving object must pass) and tested on the fifth (leave-one-video-out).
(B) Person-in-zone (the 'intrusion' situation): ImageNet ResNet-18 global features + logistic head, leave-one-video-out,
    FP32 vs INT8 backbone (head trained on FP32 features, deployed on INT8).
(C) Event view: k-of-n debounced person episodes vs ground-truth episodes, and the JSON uplink that results.
"""
import glob
import io
import json
import os

import numpy as np
import pandas as pd
from PIL import Image

from .. import preprocess as pp
from . import common as C
from .fetch import DATA
from .dfire import POOL


def load():
    vids = []
    for f in sorted(glob.glob(os.path.join(DATA, "cctv", "data", "video*.parquet"))):
        d = pd.read_parquet(f)
        imgs = [r["bytes"] for r in d["image"]]
        person = np.array([any(t == "person" for t in L["object_type"]) for L in d["labels"]])
        moving = np.array([any(int(s) == 0 for s in L["rotation_y"]) for L in d["labels"]])
        vids.append({"name": os.path.basename(f).split("-")[0], "imgs": imgs, "person": person, "moving": moving,
                     "size": Image.open(io.BytesIO(imgs[0])).size})
    return vids


def motion_scores(imgs):
    """Same edge pre-processing as the synthetic pipeline: grey 320x180 -> 3x3 area 96x96 -> mean |frame diff|."""
    small = [pp.downscale(np.asarray(Image.open(io.BytesIO(b)).convert("L").resize((320, 180), Image.BILINEAR), np.float32)) for b in imgs]
    return np.array([0.0] + [pp.motion_energy(small[i], small[i - 1]) for i in range(1, len(small))])


def episodes(mask, min_len=1):
    ep, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        if not m and start is not None:
            if i - start >= min_len:
                ep.append((start, i))
            start = None
    return ep


def debounce(p, k=5, n=7, thr=0.6):  # same k-of-n as the deployed edge fusion engine (demo.py)
    hits = (p > thr).astype(int)
    return np.array([hits[max(0, i - n + 1):i + 1].sum() >= k for i in range(len(hits))])


def run():
    vids = load()
    res = {"dataset": "IndustrialDetectionStaticCameras (5 videos)", "videos": {v["name"]: {"frames": len(v["imgs"]), "size": v["size"],
           "frames_with_person": int(v["person"].sum()), "frames_with_moving_object": int(v["moving"].sum())} for v in vids}}
    # (A) motion gate
    ms = [motion_scores(v["imgs"]) for v in vids]
    gate = {}
    for i, v in enumerate(vids):
        tr_s = np.concatenate([ms[j][vids[j]["moving"]] for j in range(len(vids)) if j != i])
        thr = float(np.quantile(tr_s, 0.05))
        passed = ms[i] > thr
        gate[v["name"]] = {"threshold": thr, "auroc": C.auroc(v["moving"], ms[i]), "recall_moving": float(passed[v["moving"]].mean()),
                           "skip_rate": float(1 - passed.mean()), "skip_rate_when_static": float(1 - passed[~v["moving"]].mean())}
    res["motion_gate"] = {"per_video": gate, **{k: float(np.mean([g[k] for g in gate.values()])) for k in ["auroc", "recall_moving", "skip_rate"]}}
    print(f"  cctv gate: AUROC {res['motion_gate']['auroc']:.3f} recall {res['motion_gate']['recall_moving']:.3f} skip {res['motion_gate']['skip_rate']:.3f}", flush=True)
    # (B) person-in-zone, FP32 vs INT8
    fp32 = C.tap(os.path.join(DATA, "models", "resnet18.onnx"), [POOL], os.path.join(C.WORK, "r18_pool_fp32.onnx"))
    X = [np.stack([C.load_image(b, crop=False) for b in v["imgs"]]) for v in vids]
    int8 = os.path.join(C.WORK, "r18_pool_int8_cctv.onnx")
    cal = np.concatenate([x[::60] for x in X])
    qinfo = C.quantize(fp32, cal, int8)
    F = {p: [C.run(C.session(path), x)[0].reshape(len(x), -1) for x in X] for p, path in [("fp32", fp32), ("int8", int8)]}
    np.savez(os.path.join(C.WORK, "cctv_features.npz"), **{f"{p}_{i}": f for p in F for i, f in enumerate(F[p])})
    per, ev = {}, {}
    for i, v in enumerate(vids):
        head = C.train_linear(np.concatenate([F["fp32"][j] for j in range(len(vids)) if j != i]),
                              np.concatenate([vids[j]["person"] for j in range(len(vids)) if j != i]).astype(int), 2, l2=1e-2)
        per[v["name"]] = {}
        for p in ("fp32", "int8"):
            pr = head(F[p][i])[:, 1]
            per[v["name"]][p] = {"auroc": C.auroc(v["person"], pr), "acc": float(((pr > 0.5) == v["person"]).mean())}
            if p == "int8":
                deb = debounce(pr)
                gt_ep, det_ep = episodes(v["person"], 5), episodes(deb)
                hit = sum(any(a < e2 and s2 < b for s2, e2 in det_ep) for a, b in gt_ep)
                false = sum(not any(a < e2 and s2 < b for a, b in episodes(v["person"])) for s2, e2 in det_ep)
                ev[v["name"]] = {"gt_episodes": len(gt_ep), "detected": hit, "false_episodes": false, "events": len(det_ep)}
    res["person_in_zone"] = {"quantization": qinfo, "per_video": per,
                             **{f"mean_auroc_{p}": float(np.mean([per[k][p]["auroc"] for k in per])) for p in ("fp32", "int8")},
                             **{f"mean_acc_{p}": float(np.mean([per[k][p]["acc"] for k in per])) for p in ("fp32", "int8")}}
    tot = {k: sum(e[k] for e in ev.values()) for k in ["gt_episodes", "detected", "false_episodes", "events"]}
    ev_bytes = 320 * 1.15  # measured mean event JSON (~314 B) + protocol overhead
    res["events"] = {"per_video": ev, **tot, "episode_recall": tot["detected"] / max(1, tot["gt_episodes"]),
                     "uplink_bytes": tot["events"] * ev_bytes,
                     "raw_jpeg_bytes": int(sum(len(b) for v in vids for b in v["imgs"])),
                     "note": "raw_jpeg_bytes = every frame as the (already compressed, low-res) JPEG in the dataset"}
    res["latency_ms_batch1"] = {"fp32": C.latency_ms(fp32, X[0][:1]), "int8": C.latency_ms(int8, X[0][:1])}
    print(f"  cctv person: AUROC fp32 {res['person_in_zone']['mean_auroc_fp32']:.3f} int8 {res['person_in_zone']['mean_auroc_int8']:.3f}; "
          f"episodes {tot['detected']}/{tot['gt_episodes']} (false {tot['false_episodes']})", flush=True)
    return C.save("cctv", res)


if __name__ == "__main__":
    run()
