"""Download public datasets / pretrained backbones (subsets, deterministic, resumable) into ./data.

    python -m jetson_sim.real.fetch all          # or: dcase mvtec dfire cctv esc50 models
"""
import io
import json
import os
import random
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.environ.get("JETSON_SIM_DATA", os.path.join(ROOT, "data"))
HF = "https://huggingface.co"

SOURCES = {
    "dcase": "LakoreAI/stgram-mfn-dcase2020-dev",
    "mvtec": "TheoM55/mvtec_anomaly_detection",
    "dfire": "badsaarow/d-fire",
    "cctv": "jjldo21/IndustrialDetectionStaticCameras",
    "esc50": "ashraq/esc50",
}
BACKBONES = {
    # ImageNet-pretrained ResNet-18 (microsoft/resnet-18, Apache-2.0), ONNX export by the Transformers.js project
    "resnet18.onnx": f"{HF}/Xenova/resnet-18/resolve/main/onnx/model.onnx",
    # YAMNet (AudioSet-pretrained, 521 classes), ONNX export published by Qualcomm AI Hub
    "yamnet_onnx.zip": "https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/yamnet/releases/v0.69.0/yamnet-onnx-float.zip",
}
DCASE_TYPES = ["fan", "pump", "slider", "valve", "ToyCar", "ToyConveyor"]
MVTEC_CATS = ["bottle", "cable", "capsule", "metal_nut", "screw", "transistor", "grid", "tile"]


def _get(url, dst, retries=8):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for k in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "jetson-sim-fetch"}), timeout=120) as r:
                data = r.read()
            tmp = dst + ".part"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, dst)
            return dst
        except Exception as e:  # noqa: BLE001
            if k == retries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(min(60, 2 ** k * (5 if "429" in str(e) else 1)))  # back off (HF rate limit)
    return dst


def _listing(repo):
    cache = os.path.join(DATA, "_listings", repo.replace("/", "__") + ".json")
    if not os.path.exists(cache):
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        with urllib.request.urlopen(f"{HF}/api/datasets/{repo}", timeout=120) as r:
            files = [s["rfilename"] for s in json.load(r)["siblings"]]
        json.dump(files, open(cache, "w"))
    return json.load(open(cache))


def _pull(repo, paths, sub, workers=16):
    def one(p):
        return _get(f"{HF}/datasets/{repo}/resolve/main/{urllib.parse.quote(p)}", os.path.join(DATA, sub, p))
    with ThreadPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(one, paths)):
            if i % 500 == 0:
                print(f"  {sub}: {i}/{len(paths)}", flush=True)
    json.dump({"source": f"{HF}/datasets/{repo}", "files": sorted(paths)}, open(os.path.join(DATA, sub, "MANIFEST.json"), "w"), indent=0)


def fetch_dcase(n_train=600, n_test=400, seed=0):
    """Per machine type: n_train normal training clips + n_test test clips, stratified over machine IDs and normal/anomaly."""
    files = [f for f in _listing(SOURCES["dcase"]) if f.endswith(".wav")]
    rng, pick = random.Random(seed), []
    for t in DCASE_TYPES:
        tr = sorted(f for f in files if f.startswith(t + "/train/"))
        te = sorted(f for f in files if f.startswith(t + "/test/"))
        pick += rng.sample(tr, min(n_train, len(tr)))
        groups = {}
        for f in te:
            name = f.split("/")[-1]
            groups.setdefault((name.split("_")[0], name.split("_")[2]), []).append(f)  # (normal|anomaly, id)
        per = max(1, n_test // len(groups))
        for g in sorted(groups):
            pick += rng.sample(groups[g], min(per, len(groups[g])))
    _pull(SOURCES["dcase"], pick, "dcase", workers=4)


def fetch_dcase_confirm(n_test=400, seed=1):
    """A second, disjoint stratified test sample per machine type (never used for any design choice): confirmation set."""
    used = set(json.load(open(os.path.join(DATA, "dcase", "MANIFEST.json")))["files"])
    files = [f for f in _listing(SOURCES["dcase"]) if f.endswith(".wav") and "/test/" in f and f not in used]
    rng, pick = random.Random(seed), []
    for t in DCASE_TYPES:
        groups = {}
        for f in sorted(f for f in files if f.startswith(t + "/test/")):
            name = f.split("/")[-1]
            groups.setdefault((name.split("_")[0], name.split("_")[2]), []).append(f)
        per = max(1, n_test // len(groups))
        for g in sorted(groups):
            pick += rng.sample(groups[g], min(per, len(groups[g])))
    _pull(SOURCES["dcase"], pick, "dcase_confirm", workers=4)


def fetch_mvtec(cats=MVTEC_CATS, n_train=200):
    """n_train defect-free training images (None: all; more did not help, see docs/DATASETS.md) + the full test set."""
    files = [f for f in _listing(SOURCES["mvtec"]) if f.endswith(".png")]
    rng, pick = random.Random(0), []
    for c in cats:
        tr = sorted(f for f in files if f.startswith(f"images/train/{c}/good/"))
        pick += tr if n_train is None else rng.sample(tr, min(n_train, len(tr)))
        pick += sorted(f for f in files if f.startswith(f"images/test/{c}/"))
    _pull(SOURCES["mvtec"], pick, "mvtec")


def fetch_parquets(key, *patterns):
    files = [f for f in _listing(SOURCES[key]) if f.endswith(".parquet") and any(p in f for p in patterns)]
    _pull(SOURCES[key], files, key, workers=4)


def fetch_models():
    d = os.path.join(DATA, "models")
    for name, url in BACKBONES.items():
        _get(url, os.path.join(d, name))
    z = os.path.join(d, "yamnet_onnx.zip")
    if not os.path.exists(os.path.join(d, "yamnet")):
        zipfile.ZipFile(z).extractall(os.path.join(d, "yamnet"))


def main(argv):
    what = argv or ["all"]
    jobs = {
        "models": fetch_models,
        "cctv": lambda: fetch_parquets("cctv", "data/"),
        "esc50": lambda: fetch_parquets("esc50", "data/"),
        "dfire": lambda: fetch_parquets("dfire", "data/test-", "data/train-"),
        "mvtec": fetch_mvtec,
        "dcase": fetch_dcase,
        "dcase_confirm": fetch_dcase_confirm,
    }
    for k, fn in jobs.items():
        if "all" in what or k in what:
            print(f"[fetch] {k}", flush=True)
            fn()
    print("[fetch] done ->", DATA)


if __name__ == "__main__":
    main(sys.argv[1:])
