#!/usr/bin/env python3
"""Assemble the GitHub Pages site into _site/ (landing page + live in-browser edge node + calculator + report/slides).

    python scripts/build_site.py            # needs onnxruntime-web: `npm install --prefix site` (or ORT_WEB_DIST=...)
    python -m http.server -d _site 8000     # preview
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from jetson_sim.calculator import bandwidth, load_assumptions  # noqa: E402

OUT = os.path.join(ROOT, "_site")
REPO = "https://github.com/gauravrai1704/Jetson_sim"
ORT_FILES = ["ort.wasm.min.js", "ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs"]


def ort_dist():
    for d in [os.environ.get("ORT_WEB_DIST", ""), "site/node_modules/onnxruntime-web/dist", "node_modules/onnxruntime-web/dist"]:
        if d and all(os.path.exists(os.path.join(d, f)) for f in ORT_FILES):
            return d
    print("onnxruntime-web not found -> npm install --prefix site", file=sys.stderr)
    subprocess.run(["npm", "install", "--no-audit", "--no-fund", "--prefix", "site"], check=True)
    return "site/node_modules/onnxruntime-web/dist"


def n_tests():
    r = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], capture_output=True, text=True)
    m = re.search(r"(\d+) tests? collected", r.stdout)
    return m.group(1) if m else "30+"


def values():
    A = load_assumptions()
    R = json.load(open("results/latest.json"))
    D = json.load(open("results/demo_summary.json"))
    M = json.load(open("models/models.json"))
    BW = bandwidth({}, A)
    v, a = R["accuracy"]["video"], R["accuracy"]["audio"]
    vm = M["video"]
    pct = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    pts = lambda x: f"{100 * x:+.1f}"  # noqa: E731
    host = R["meta"]["host"]
    return {
        "repo": REPO, "repo_short": REPO.replace("https://", ""), "built": time.strftime("%Y-%m-%d"),
        "reduction": f"{BW['reduction_factor']:,.0f}", "raw_mbps": f"{BW['raw_mbps']:.1f}", "edge_kbps": f"{BW['edge_mbps'] * 1000:.1f}",
        "saving": f"{BW['saving_eur_month']:,.0f}", "payback_days": f"{BW['payback_months'] * 30.4:.0f}",
        "tco_edge": f"{BW['tco_3y_edge_eur']:,.0f}", "tco_raw": f"{BW['tco_3y_raw_eur']:,.0f}",
        "fp32_acc": pct(v["fp32"]["clean"]["acc"]), "int8_acc": pct(v["int8"]["clean"]["acc"]),
        "delta_pts": pts(v["delta_acc_clean"]), "agree": pct(v["agreement_clean"]),
        "fp32_s": pct(v["fp32"]["stressed"]["acc"]), "int8_s": pct(v["int8"]["stressed"]["acc"]), "delta_s": pts(v["delta_acc_stressed"]),
        "afp32": f"{pct(a['fp32']['clean']['acc'])} / {pct(a['fp32']['stressed']['acc'])}",
        "aint8": f"{pct(a['int8']['clean']['acc'])} / {pct(a['int8']['stressed']['acc'])}", "adelta": pts(a["delta_acc_clean"]),
        "nv": v["n_samples"], "na": a["n_samples"],
        "fp32_kb": f"{vm['fp32_bytes'] / 1000:.0f}", "int8_kb": f"{vm['int8_bytes'] / 1000:.0f}", "size_x": f"{vm['fp32_bytes'] / vm['int8_bytes']:.1f}",
        "speedup": f"{max(x['inference_speedup_p50'] for x in R['int8_vs_fp32'].values()):.2f}",
        "cal_minmax": pct(vm["calibration_ablation"]["minmax"]["agreement"]), "cal_pct": pct(vm["calibration_ablation"]["percentile"]["agreement"]),
        "cal_conv0": pct(vm["layer_sensitivity"]["conv0"]["agreement_if_fp32"]),
        "host": host["cpu"], "threads": host["threads"], "ort": host["onnxruntime"], "ticks": R["meta"]["ticks"],
        "demo_fused": D["events_by_source"]["fused"], "recall": pct(D["event_metrics"]["incident_recall"]),
        "demo_bytes": f"{D['uplink_bytes'] / 1000:.1f}", "demo_raw": f"{D['raw_equivalent_bytes'] / 1e6:.1f}",
        "max_queue": D["max_queue"], "prec_ex": pct(D["event_metrics"]["precision_excl_injected_drift"]),
        "n_tests": n_tests(),
    }


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT)
    html = open("site/index.html").read()
    vals = values()
    html = re.sub(r"\{\{(\w+)\}\}", lambda m: str(vals[m.group(1)]), html)
    open(os.path.join(OUT, "index.html"), "w").write(html)
    for f in ["style.css", "edge-sim.js", "live.js", "infer-worker.js"]:
        shutil.copy(os.path.join("site", f), OUT)
    shutil.copytree("web", os.path.join(OUT, "calculator"))
    shutil.copytree("docs/figures", os.path.join(OUT, "figures"))
    os.makedirs(os.path.join(OUT, "models"))
    for f in os.listdir("models"):
        if f.endswith(".onnx"):
            shutil.copy(os.path.join("models", f), os.path.join(OUT, "models"))
    for src, dst in [("report/report.pdf", "report.pdf"), ("slides/slides.pdf", "slides.pdf"), ("slides/slides.pptx", "slides.pptx"),
                     ("docs/demo_mosaic.gif", "demo_mosaic.gif"), ("results/latest.json", "results.json")]:
        if os.path.exists(src):
            shutil.copy(src, os.path.join(OUT, dst))
    d = ort_dist()
    os.makedirs(os.path.join(OUT, "vendor"))
    for f in ORT_FILES:
        shutil.copy(os.path.join(d, f), os.path.join(OUT, "vendor"))
    open(os.path.join(OUT, ".nojekyll"), "w").close()
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(OUT) for f in fs)
    print(f"site -> {OUT} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
