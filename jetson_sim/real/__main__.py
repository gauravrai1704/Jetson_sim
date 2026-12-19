"""python -m jetson_sim.real [fetch] [dcase mvtec dfire cctv esc50] [summary]   (no args: everything)"""
import json
import os
import sys

from . import common as C
from .fetch import main as fetch_main


def summary():
    """results/real/summary.json + docs/figures/real_data.png from the per-dataset results."""
    R = {k: json.load(open(os.path.join(C.OUT, k + ".json"))) for k in ["dcase", "dcase_gauss", "mvtec", "dfire", "cctv", "esc50"]
         if os.path.exists(os.path.join(C.OUT, k + ".json"))}
    rows = []
    if "dcase" in R:
        r = R["dcase"]
        rows.append({"dataset": "MIMII + ToyADMOS (DCASE 2020 T2)", "modality": "machine sound",
                     "task": "fault detection, official autoencoder re-implemented (6 machine types)",
                     "metric": "AUC", "fp32": r["mean_auc_fp32"], "int8": r["mean_auc_int8"], "reference": r["mean_auc_baseline"],
                     "reference_name": "official DCASE baseline (full train set)"})
    if "dcase_gauss" in R:
        r = R["dcase_gauss"]
        rows.append({"dataset": "MIMII + ToyADMOS: edge detector", "modality": "machine sound",
                     "task": "fault detection, per-machine Gaussian, no neural network (unseen confirmation clips)",
                     "metric": "AUC", "fp32": r["mean_auc_confirm"], "int8": None, "reference": r["mean_auc_baseline"],
                     "reference_name": f"official DCASE baseline; beaten on {r['types_beating_baseline_auc_confirm']}/6 machine types"})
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
                     "reference_name": "human listeners (Piczak 2015); dataset CNN baseline 0.645"})
    for r in rows:
        r["beats_reference"] = bool(r["reference"] and r["fp32"] > r["reference"] and (r["int8"] is None or r["int8"] > r["reference"]))
    out = {"rows": rows}
    C.save("summary", out)
    try:
        _figure(rows)
    except Exception as e:  # noqa: BLE001
        print("figure skipped:", e)
    for r in rows:
        q = f"INT8 {r['int8']:.3f}  Δ {100 * (r['int8'] - r['fp32']):+.1f} pts" if r["int8"] is not None else "(no neural network)"
        print(f"  {r['dataset']:34s} {r['metric']:12s} FP32 {r['fp32']:.3f}  {q}" + ("  > reference" if r["beats_reference"] else ""))
    return out


def _figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, ax = plt.subplots(figsize=(11, 3.8), dpi=160)
    x = np.arange(len(rows))
    for i, r in enumerate(rows):
        if r["int8"] is None:  # no network to quantize: one bar
            ax.bar(i, r["fp32"], 0.5, color="#59a14f", label="edge detector (no NN)")
            ax.text(i, r["fp32"] + 0.01, "no NN", ha="center", fontsize=8)
        else:
            ax.bar(i - 0.2, r["fp32"], 0.38, color="#4e79a7", label="FP32")
            ax.bar(i + 0.2, r["int8"], 0.38, color="#f28e2b", label="INT8 (QDQ)")
            ax.text(i + 0.2, r["int8"] + 0.01, f"{round(100 * (r['int8'] - r['fp32']), 1) + 0.0:+.1f}".replace("+0.0", "0.0"), ha="center", fontsize=8)
        if r["reference"]:
            ax.plot([i - 0.42, i + 0.42], [r["reference"]] * 2, color="#333", lw=1.2, ls="--", label="published reference")
        if r.get("beats_reference"):
            top = max(r["fp32"], r["int8"] or 0)
            ax.text(i, top + 0.045, "✓ beats reference", ha="center", fontsize=8, color="#2e7d32", fontweight="bold")
    h, lab = ax.get_legend_handles_labels()
    keep = dict(zip(lab, h))
    names = {"MIMII + ToyADMOS (DCASE 2020 T2)": "MIMII + ToyADMOS\nDCASE AE (INT8 study)"}
    ax.set_xticks(x, [f"{names.get(r['dataset'], r['dataset'].replace(': ', chr(10)))}\n{r['metric']}" for r in rows], fontsize=7.5)
    ax.set_ylim(0.5, 1.06)
    ax.set_ylabel("score")
    ax.set_title("Real public data: FP32 vs INT8 (numbers above bars: INT8 Δ in points)", fontsize=9, pad=24)
    ax.legend(keep.values(), keep.keys(), fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False)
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
            if name == "dcase":
                from . import dcase
                dcase.quant_ablation()
                dcase.run_gauss()
            if name == "esc50":
                __import__("jetson_sim.real.esc50", fromlist=["x"]).plain_int8_check()
    if "summary" in steps or argv == []:
        summary()


if __name__ == "__main__":
    main(sys.argv[1:])
