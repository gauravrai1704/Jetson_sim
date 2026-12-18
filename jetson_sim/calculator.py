"""Jetson hardware sizing + bandwidth / cost-reduction estimator.

Pure functions over `assumptions.json`. The web UI (web/calc.js) implements the identical
maths; tests/test_calculator.py::test_js_python_parity keeps the two in lock-step.
"""
from __future__ import annotations

import json
import math
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
TIERS = ("orin_nano_8gb", "orin_nx_16gb", "agx_orin_64gb")


def load_assumptions(path=None) -> dict:
    with open(path or os.path.join(_HERE, "assumptions.json")) as f:
        return json.load(f)


DEFAULT_SCENARIO = {
    "video_streams": 8, "resolution": "1080p", "camera_fps": 15, "analytics_fps": 15,
    "video_gflops": 0.1304, "video_model_mb": 0.83,
    "audio_streams": 8, "audio_windows_per_s": 2, "audio_gflops": 0.0063,
    "precision": "int8", "super_mode": True,
    "codec": "h265", "audio_codec": "opus", "hours_per_day": 24,
    "events_per_hour_per_stream": 6, "snapshot_fraction": None, "efficiency": None, "data_eur_per_gb": None,
}


def _sc(s):
    out = dict(DEFAULT_SCENARIO)
    out.update({k: v for k, v in (s or {}).items() if v is not None or k not in out})
    return out


def tier_peak_tflops(tier: dict, precision: str, A: dict, super_mode=True) -> float:
    cm = A["compute_model"]
    tops = tier["int8_tops_sparse"] if super_mode else tier["int8_tops_sparse_legacy"]
    dense_int8 = tops * cm["sparse_to_dense"]
    if precision == "int8":
        return dense_int8
    if precision == "fp16":
        return dense_int8 * cm["fp16_vs_int8_dense"]
    clock = tier["gpu_clock_ghz"] * (1.0 if super_mode or tier["int8_tops_sparse"] == tier["int8_tops_sparse_legacy"]
                                     else tier["int8_tops_sparse_legacy"] / tier["int8_tops_sparse"])
    return tier["gpu_cuda_cores"] * 2 * clock / 1000.0


def size_tier(key: str, scenario=None, A=None) -> dict:
    A = A or load_assumptions()
    s = _sc(scenario)
    t, cm, mm = A["jetson_tiers"][key], A["compute_model"], A["memory_model"]
    prec = s["precision"]
    eff = s["efficiency"] if s["efficiency"] is not None else cm["efficiency"][prec]
    peak = tier_peak_tflops(t, prec, A, s["super_mode"])
    effective = peak * eff
    w, h = A["resolutions"][s["resolution"]]
    bpp = {"fp32": 4, "fp16": 2, "int8": 1}[prec]

    def need(nv, na):
        req = (nv * s["analytics_fps"] * s["video_gflops"] + na * s["audio_windows_per_s"] * s["audio_gflops"]) / 1000.0
        mem = (mm["os_jetpack_gb"] + mm["runtime_ctx_gb"] + 2 * s["video_model_mb"] * bpp / 4 / 1024
               + nv * w * h * 1.5 * mm["decode_surfaces_per_stream"] / 2**30
               + mm["activation_mb_per_inference"] * min(max(nv, 1), 16) / 1024)
        dec = nv * w * h * s["camera_fps"] / (t["nvdec_1080p30_equiv"] * 1920 * 1080 * 30)
        return req / effective, mem / t["ram_gb"], dec, req, mem

    cu, mu, du, req, mem = need(s["video_streams"], s["audio_streams"])
    worst = max(cu, mu, du)
    hr = cm["headroom_target"]
    verdict = "fits" if worst <= hr else "tight" if worst <= 1.0 else "exceeds"
    ratio = s["audio_streams"] / s["video_streams"] if s["video_streams"] else 1.0
    max_streams = 0
    for n in range(1, 513):
        c2, m2, d2, _, _ = need(n, round(n * ratio))
        if max(c2, m2, d2) > hr:
            break
        max_streams = n
    bottleneck = ["compute", "memory", "decode"][[cu, mu, du].index(worst)]
    power = t["power_min_w"] + (t["power_max_w"] - t["power_min_w"]) * min(1.0, max(cu, du * 0.5))
    return {
        "tier": key, "label": t["label"], "precision": prec, "peak_tflops": round(peak, 3),
        "effective_tflops": round(effective, 3), "required_tflops": round(req, 4),
        "compute_util": round(cu, 4), "memory_gb": round(mem, 3), "memory_util": round(mu, 4), "decode_util": round(du, 4),
        "bottleneck": bottleneck, "verdict": verdict, "max_streams": max_streams,
        "est_power_w": round(power, 1), "price_usd": t["price_usd"],
        "usd_per_stream_capacity": round(t["price_usd"] / max_streams, 1) if max_streams else None,
        "units_needed": max(1, math.ceil(worst / hr)),
    }


def size_all(scenario=None, A=None) -> dict:
    A = A or load_assumptions()
    rows = [size_tier(k, scenario, A) for k in TIERS]
    fits = [r for r in rows if r["verdict"] == "fits"]
    if fits:
        rec = min(fits, key=lambda r: r["price_usd"])
        rec_units = 1
    else:  # scale out: cheapest total cost across tiers
        rec = min(rows, key=lambda r: r["units_needed"] * r["price_usd"])
        rec_units = rec["units_needed"]
    return {"tiers": rows, "recommended": rec["tier"], "recommended_units": rec_units,
            "capex_usd": rec["price_usd"] * rec_units}


def bandwidth(scenario=None, A=None, capex_usd=None, units=1, edge_power_w=None) -> dict:
    A = A or load_assumptions()
    s = _sc(scenario)
    ev, co = A["events"], A["costs"]
    secs = s["hours_per_day"] * 3600 * 30
    raw_v = s["video_streams"] * A["bitrates_mbps"][s["resolution"]][s["codec"]]
    raw_a = s["audio_streams"] * A["audio"][f"{s['audio_codec']}_kbps"] / 1000
    raw_mbps = raw_v + raw_a
    snap = ev["snapshot_fraction"] if s.get("snapshot_fraction") is None else s["snapshot_fraction"]
    eps = s["events_per_hour_per_stream"] * max(s["video_streams"], 1) / 3600
    edge_Bps = (eps * ev["bytes_per_event"] * (1 + ev["protocol_overhead"]) + eps * snap * ev["snapshot_kb"] * 1024
                + units * ev["heartbeat_bytes"] * (1 + ev["protocol_overhead"]) / ev["heartbeat_period_s"])
    edge_mbps = edge_Bps * 8 / 1e6
    gb = lambda mbps: mbps * 1e6 / 8 * secs / 1e9  # noqa: E731
    raw_gb, edge_gb = gb(raw_mbps), gb(edge_mbps)
    hours = s["hours_per_day"] * 30
    fx = co["usd_to_eur"]
    data_price = co["data_eur_per_gb"] if s.get("data_eur_per_gb") is None else s["data_eur_per_gb"]
    if edge_power_w is None or capex_usd is None:
        sz = size_all(s, A)
        rec = next(t for t in sz["tiers"] if t["tier"] == sz["recommended"])
        capex_usd = sz["capex_usd"] if capex_usd is None else capex_usd
        edge_power_w = rec["est_power_w"] * sz["recommended_units"] if edge_power_w is None else edge_power_w
    gpus = math.ceil(s["video_streams"] / co["server_gpu_streams_capacity"]) if s["video_streams"] else 0
    raw_cost = {"data": raw_gb * data_price, "server_compute": gpus * co["server_gpu_usd_per_hour"] * hours * fx,
                "storage": raw_gb * co["retention_days"] / 30 * co["storage_usd_per_gb_month"] * fx}
    edge_cost = {"data": edge_gb * data_price, "server_compute": co["server_cpu_usd_per_hour_events"] * hours * fx,
                 "storage": edge_gb * co["retention_days"] / 30 * co["storage_usd_per_gb_month"] * fx,
                 "edge_energy": edge_power_w / 1000 * hours * co["energy_eur_per_kwh"]}
    raw_total, edge_total = sum(raw_cost.values()), sum(edge_cost.values())
    capex_eur = capex_usd * fx
    saving = raw_total - edge_total
    return {
        "raw_mbps": round(raw_mbps, 4), "edge_mbps": round(edge_mbps, 6), "events_per_s": round(eps, 5),
        "raw_gb_month": round(raw_gb, 2), "edge_gb_month": round(edge_gb, 4),
        "bandwidth_reduction": round(1 - edge_mbps / raw_mbps, 6) if raw_mbps else 0.0,
        "reduction_factor": round(raw_mbps / edge_mbps, 1) if edge_mbps else None,
        "raw_cost_eur_month": {k: round(v, 2) for k, v in raw_cost.items()},
        "edge_cost_eur_month": {k: round(v, 2) for k, v in edge_cost.items()},
        "raw_total_eur_month": round(raw_total, 2), "edge_total_eur_month": round(edge_total, 2),
        "saving_eur_month": round(saving, 2), "edge_capex_eur": round(capex_eur, 2),
        "payback_months": round(capex_eur / saving, 2) if saving > 0 else None,
        "tco_3y_raw_eur": round(36 * raw_total, 2), "tco_3y_edge_eur": round(capex_eur + 36 * edge_total, 2),
        "server_gpus_raw": gpus, "uplink_required_mbps_raw": round(raw_mbps * 1.3, 2),
        "uplink_required_mbps_edge": round(edge_mbps * 1.3 + ev["snapshot_kb"] * 8.192 / 1000, 4),  # + 1 snapshot/s burst
    }


def scenario_from_bench(bench: dict, scenario=None) -> dict:
    """Use the measured model FLOPs / sizes from a benchmark run."""
    s = dict(scenario or {})
    m = bench["meta"]["models"]
    s.setdefault("video_gflops", m["video"]["gflops"])
    s.setdefault("audio_gflops", m["audio"]["gflops"])
    s.setdefault("video_model_mb", m["video"]["fp32_bytes"] / 1e6)
    return s
