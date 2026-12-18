#!/usr/bin/env python3
"""Turn trtexec logs from run_trt.sh into *measured* efficiency factors for the sizing model.

    python3 scripts/jetson/calibrate_from_trt.py results/jetson_<host>_<stamp> --tier orin_nx_16gb

realised_efficiency = (inferences/s * GFLOP/inference) / (dense peak TFLOPS for that precision)
Writes <dir>/calibration.json; pass the efficiency to the web UI (Advanced) or CLI.
"""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from jetson_sim.calculator import load_assumptions, tier_peak_tflops  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--tier", required=True, choices=["orin_nano_8gb", "orin_nx_16gb", "agx_orin_64gb"])
    ap.add_argument("--models", default="models")
    a = ap.parse_args()
    A = load_assumptions()
    meta = json.load(open(os.path.join(a.models, "models.json")))
    rows = []
    for log in sorted(glob.glob(os.path.join(a.dir, "*_b*.log"))):
        m = re.match(r"(video|audio)_(fp32|fp16|int8)_b(\d+)\.log", os.path.basename(log))
        if not m:
            continue
        mod, prec, b = m.group(1), m.group(2), int(m.group(3))
        txt = open(log).read()
        q = re.search(r"Throughput: ([\d.]+) qps", txt)
        lat = re.search(r"Latency: min = ([\d.]+) ms, max = ([\d.]+) ms, mean = ([\d.]+) ms, median = ([\d.]+) ms", txt)
        if not q:
            continue
        inf_s = float(q.group(1)) * b
        gflops = inf_s * meta[mod]["gflops"]
        peak = tier_peak_tflops(A["jetson_tiers"][a.tier], prec, A) * 1000
        rows.append({"model": mod, "precision": prec, "batch": b, "inferences_per_s": round(inf_s, 1),
                     "median_ms": float(lat.group(4)) if lat else None, "achieved_gflops": round(gflops, 1),
                     "realised_efficiency": round(gflops / peak, 4)})
    best = {}
    for r in rows:
        if r["model"] == "video":
            best[r["precision"]] = max(best.get(r["precision"], 0), r["realised_efficiency"])
    out = {"tier": a.tier, "runs": rows, "efficiency_by_precision": best}
    json.dump(out, open(os.path.join(a.dir, "calibration.json"), "w"), indent=2)
    for r in rows:
        print(r)
    print("efficiency (video, best batch):", best)


if __name__ == "__main__":
    main()
