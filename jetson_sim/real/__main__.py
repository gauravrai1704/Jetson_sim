"""python -m jetson_sim.real [fetch] [dcase mvtec dfire cctv esc50] [summary]   (no args: everything)"""
import json
import os
import sys

from . import common as C
from .fetch import main as fetch_main


def summary():
    """results/real/summary.json + docs/figures/real_data.png from the per-dataset results."""
    R = {k: json.load(open(os.path.join(C.OUT, k + ".json"))) for k in ["dcase", "mvtec", "dfire", "cctv", "esc50"]
         if os.path.exists(os.path.join(C.OUT, k + ".json"))}
    rows = []
    if "dcase" in R:
        r = R["dcase"]
        rows.append({"dataset": "MIMII + ToyADMOS (DCASE 2020 T2)", "modality": "machine sound", "task": "unsupervised fault detection (6 machine types)",
                     "metric": "AUC", "fp32": r["mean_auc_fp32"], "int8": r["mean_auc_int8"], "reference": r["mean_auc_baseline"],
                     "reference_name": "official DCASE baseline (full train set)"})
    if "mvtec" in R:
        r = R["mvtec"]
        rows.append({"dataset": "MVTec AD", "modality": "inspection camera", "task": f"unsupervised defect detection ({len(r['categories'])} categories)",
                     "metric": "image AUROC", "fp32": r["mean_auroc_fp32"], "int8": r["mean_auroc_int8"], "reference": r["mean_published"],
                     "reference_name": "PatchCore, WideResNet-50 (CVPR 2022)"})
    if "dfire" in R:
        r = R["dfire"]
        rows.append({"dataset": "D-Fire", "modality": "camera", "task": f"fire / smoke alarm ({r['n_test']} test images)",
                     "metric": "alarm AUROC", "fp32": r["fp32"]["any_alarm"]["auroc"], "int8": r["int8"]["any_alarm"]["auroc"], "reference": None, "reference_name": ""})
    if "cctv" in R:
        r = R["cctv"]
        rows.append({"dataset": "Industrial static cameras", "modality": "factory CCTV", "task": "person in zone (leave-one-video-out)",
                     "metric": "AUROC", "fp32": r["person_in_zone"]["mean_auroc_fp32"], "int8": r["person_in_zone"]["mean_auroc_int8"], "reference": None, "reference_name": ""})
    if "esc50" in R:
        r = R["esc50"]
        rows.append({"dataset": "ESC-50", "modality": "environmental sound", "task": "50-class event recognition (5-fold CV)",
                     "metric": "accuracy", "fp32": r["fp32"]["acc"], "int8": r["int8"]["acc"], "reference": r["human_accuracy_reference"],
                     "reference_name": "human listeners (Piczak 2015)"})
    out = {"rows": rows}
    C.save("summary", out)
    try:
        _figure(rows)
    except Exception as e:  # noqa: BLE001
        print("figure skipped:", e)
    for r in rows:
        print(f"  {r['dataset']:34s} {r['metric']:12s} FP32 {r['fp32']:.3f}  INT8 {r['int8']:.3f}  Δ {100 * (r['int8'] - r['fp32']):+.1f} pts")
    return out


def _figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=160)
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [r["fp32"] for r in rows], 0.38, label="FP32", color="#4e79a7")
    ax.bar(x + 0.2, [r["int8"] for r in rows], 0.38, label="INT8 (QDQ)", color="#f28e2b")
    for i, r in enumerate(rows):
        ax.text(i + 0.2, r["int8"] + 0.01, f"{round(100 * (r['int8'] - r['fp32']), 1) + 0.0:+.1f}".replace("+0.0", "0.0"), ha="center", fontsize=8)
        if r["reference"]:
            ax.plot([i - 0.42, i + 0.42], [r["reference"]] * 2, color="#333", lw=1.2, ls="--")
    ax.set_xticks(x, [f"{r['dataset']}\n{r['metric']}" for r in rows], fontsize=8)
    ax.set_ylim(0.5, 1.02)
    ax.set_ylabel("score")
    ax.set_title("Real public data: FP32 vs INT8 (numbers above bars: INT8 Δ in points; dashed: published reference)", fontsize=9)
    ax.legend(fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.join(C.ROOT, "docs", "figures"), exist_ok=True)
    fig.savefig(os.path.join(C.ROOT, "docs", "figures", "real_data.png"))


def main(argv):
    steps = argv or ["fetch", "dcase", "mvtec", "dfire", "cctv", "esc50", "summary"]
    if "fetch" in steps:
        fetch_main(["all"])
    os.makedirs(C.WORK, exist_ok=True)
    for name in ["dcase", "mvtec", "dfire", "cctv", "esc50"]:
        if name in steps:
            print(f"[real] {name}", flush=True)
            __import__(f"jetson_sim.real.{name}", fromlist=["run"]).run()
            if name == "esc50":
                __import__("jetson_sim.real.esc50", fromlist=["x"]).plain_int8_check()
    if "summary" in steps or argv == []:
        summary()


if __name__ == "__main__":
    main(sys.argv[1:])
