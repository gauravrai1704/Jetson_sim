"""Static figures for the technical report and slides (from results/*.json)."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .calculator import TIERS, bandwidth, load_assumptions, size_tier  # noqa: E402

S1, S2, S3, INK2, GRID, CRIT = "#257de0", "#f47230", "#00b894", "#666666", "#e7e7e7", "#dc3c3d"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})


def _save(fig, out, name):
    fig.savefig(os.path.join(out, name))
    plt.close(fig)


def make_all(results="results", out="docs/figures"):
    os.makedirs(out, exist_ok=True)
    r = json.load(open(os.path.join(results, "latest.json")))
    runs = [x for x in r["runs"] if not x["gating"]]
    streams = sorted({x["n_video"] for x in runs})
    get = lambda p, f: [f(next(x for x in runs if x["precision"] == p and x["n_video"] == n)) for n in streams]  # noqa

    # 1. throughput + latency
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for p, c in (("fp32", S1), ("int8", S2)):
        ax[0].plot(streams, get(p, lambda x: x["video_frames_per_s"]), "-o", color=c, lw=2, label=p.upper())
        ax[1].plot(streams, get(p, lambda x: x["tick_latency_ms"]["p95"]), "-o", color=c, lw=2, label=f"{p.upper()} p95")
        ax[1].plot(streams, get(p, lambda x: x["tick_latency_ms"]["p50"]), "--", color=c, lw=1.2, label=f"{p.upper()} p50")
    ax[1].axhline(1000 / 15, color=CRIT, ls=":", lw=1.5)
    ax[1].text(streams[0], 1000 / 15 + 2, "15 fps real-time budget", color=INK2, fontsize=8)
    for a, t, yl in ((ax[0], "Aggregate throughput", "frames / s"), (ax[1], "Per-tick latency (all streams)", "ms")):
        a.set_xscale("log", base=2)
        a.set_xticks(streams, [str(s) for s in streams])
        a.set_xlabel("concurrent video + audio streams")
        a.set_ylabel(yl)
        a.set_title(t, loc="left", fontsize=11)
        a.legend(fontsize=8)
    _save(fig, out, "throughput_latency.png")

    # 2. accuracy clean / stressed
    acc = r["accuracy"]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    labels = ["video\nclean", "video\nstressed", "audio\nclean", "audio\nstressed (0 dB)"]
    vals = {p: [acc[m][p][c]["acc"] for m in ("video", "audio") for c in ("clean", "stressed")] for p in ("fp32", "int8")}
    x = np.arange(4)
    for i, (p, c) in enumerate((("fp32", S1), ("int8", S2))):
        b = ax.bar(x + (i - 0.5) * 0.36, vals[p], 0.34, color=c, label=p.upper())
        ax.bar_label(b, [f"{v * 100:.1f}" for v in vals[p]], fontsize=7.5, padding=2)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("top-1 accuracy")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.set_title("FP32 vs INT8 accuracy (held-out seed)", loc="left", fontsize=11)
    _save(fig, out, "accuracy.png")

    # 3. confusion matrices video
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.6))
    cls = acc["video"]["classes"]
    for a, p in zip(ax, ("fp32", "int8")):
        cm = np.array(acc["video"][p]["clean"]["confusion"])
        cmn = cm / cm.sum(1, keepdims=True)
        a.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        a.grid(False)
        for i in range(len(cls)):
            for j in range(len(cls)):
                a.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cmn[i, j] > 0.5 else "#191919")
        a.set_xticks(range(len(cls)), cls, rotation=35, fontsize=8)
        a.set_yticks(range(len(cls)), cls, fontsize=8)
        a.set_xlabel("predicted")
        a.set_title(f"video {p.upper()}  acc {acc['video'][p]['clean']['acc'] * 100:.1f}%", loc="left", fontsize=10)
    ax[0].set_ylabel("true")
    _save(fig, out, "confusion_video.png")

    # 4. Jetson capacity (YOLOv8n and repo CNN) per tier / precision
    A = load_assumptions()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.1), sharey=False)
    gfl = r["meta"]["models"]["video"]["gflops"]
    for a, (name, g) in zip(ax, (("YOLOv8n @640 (8.7 GFLOP)", 8.7), ("YOLOv8s @640 (28.6 GFLOP)", 28.6))):
        precs = ["fp32", "fp16", "int8"]
        x = np.arange(3)
        for i, (k, c) in enumerate(zip(TIERS, (S1, S2, S3))):
            v = [size_tier(k, {"video_gflops": g, "precision": p}, A)["max_streams"] for p in precs]
            b = a.bar(x + (i - 1) * 0.27, v, 0.25, color=c, label=A["jetson_tiers"][k]["label"].replace("Jetson ", ""))
            a.bar_label(b, fontsize=7.5, padding=1)
        a.set_xticks(x, [p.upper() for p in precs])
        a.set_title(name, loc="left", fontsize=10)
        a.set_ylabel("1080p15 streams at ≤75% util")
    ax[0].legend(fontsize=7.5, loc="upper left")
    _save(fig, out, "jetson_capacity.png")

    # 5. cost: monthly components + 36-month cumulative
    bw = bandwidth({"video_gflops": gfl}, A)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.1))
    comps = [("data", "network data", S1), ("server_compute", "server compute", S2), ("storage", "storage", S3),
             ("edge_energy", "edge energy", INK2)]
    bottom = np.zeros(2)
    for k, n, c in comps:
        v = np.array([bw["raw_cost_eur_month"].get(k, 0), bw["edge_cost_eur_month"].get(k, 0)])
        ax[0].bar(["raw streams", "edge events"], v, 0.5, bottom=bottom, color=c, label=n, edgecolor="white", lw=1.5)
        bottom += v
    for i, t in enumerate(bottom):
        ax[0].text(i, t * 1.02 + 10, f"€{t:,.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax[0].set_ylim(0, bottom.max() * 1.18)
    ax[0].set_ylabel("EUR / month")
    ax[0].legend(fontsize=7.5)
    ax[0].set_title("Monthly cost, 8 cams + 8 mics", loc="left", fontsize=10)
    m = np.arange(0, 37)
    ax[1].plot(m, bw["raw_total_eur_month"] * m / 1000, color=S1, lw=2, label="raw streams → cloud GPU")
    ax[1].plot(m, (bw["edge_capex_eur"] + bw["edge_total_eur_month"] * m) / 1000, color=S2, lw=2, label="edge events (incl. Jetson)")
    ax[1].set_xlabel("months")
    ax[1].set_ylabel("cumulative k€")
    ax[1].legend(fontsize=8)
    ax[1].set_title(f"3-yr TCO €{bw['tco_3y_raw_eur'] / 1000:,.1f}k vs €{bw['tco_3y_edge_eur'] / 1000:,.1f}k", loc="left", fontsize=10)
    _save(fig, out, "cost.png")

    # 6. demo timeline
    tl_path = os.path.join(results, "demo_timeline.json")
    if os.path.exists(tl_path):
        tl = json.load(open(tl_path))
        t = [x["t"] for x in tl]
        fig, ax = plt.subplots(3, 1, figsize=(9, 3.6), sharex=True, gridspec_kw={"height_ratios": [2, 1, 1]})
        ax[0].plot(t, [x["temp"] for x in tl], color=S2, lw=1.6)
        ax[0].axhline(85, color=CRIT, ls=":", lw=1)
        ax[0].set_ylabel("SoC °C")
        ax[1].step(t, [x["level"] for x in tl], color=S1, where="post")
        ax[1].set_ylabel("load lvl")
        ax[1].set_yticks([0, 1, 2])
        ax[2].step(t, [1 if x["precision"] == "fp32" else 0 for x in tl], color=S3, where="post")
        ax[2].set_yticks([0, 1], ["INT8", "FP32"])
        ax[2].set_xlabel("demo time (s)")
        for a in ax:
            for s0, s1, lab in ((40, 54, "camera blind"), (56, 64, "WAN down"), (58, 70, "INT8 drift"), (76, 86, "thermal")):
                a.axvspan(s0, s1, color="#eef1f4", zorder=0)
        top = ax[0].get_ylim()[1]
        for s0, s1, lab, dy in ((40, 54, "camera blind", 3), (56, 64, "WAN down", 3), (58, 70, "INT8 drift", 12), (76, 86, "thermal ramp", 3)):
            ax[0].text((s0 + s1) / 2, top - dy, lab, ha="center", fontsize=7.5, color=INK2, va="top")
        ax[0].set_title("Live demo: injected failures and the controller's response", loc="left", fontsize=10)
        _save(fig, out, "demo_timeline.png")
    print(f"figures -> {out}/")
