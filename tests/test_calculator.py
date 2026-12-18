"""Jetson sizing + bandwidth/cost estimator (and its JS twin)."""
import copy
import json
import shutil
import subprocess

import pytest

from jetson_sim.calculator import TIERS, bandwidth, load_assumptions, size_all, size_tier

A = load_assumptions()


def test_utilisation_is_monotonic_in_streams():
    prev = 0
    for n in (1, 2, 4, 8, 16, 32):
        t = size_tier("orin_nx_16gb", {"video_streams": n, "audio_streams": n, "video_gflops": 8.7}, A)
        u = max(t["compute_util"], t["memory_util"], t["decode_util"])
        assert u > prev
        prev = u


def test_bigger_tier_never_sustains_fewer_streams():
    for prec in ("fp32", "fp16", "int8"):
        caps = [size_tier(k, {"video_gflops": 28.6, "precision": prec}, A)["max_streams"] for k in TIERS]
        assert caps == sorted(caps), (prec, caps)


def test_int8_sustains_at_least_as_many_streams_as_fp32():
    for k in TIERS:
        s = {"video_gflops": 8.7}
        assert size_tier(k, {**s, "precision": "int8"}, A)["max_streams"] >= size_tier(k, {**s, "precision": "fp32"}, A)["max_streams"]


def test_recommendation_is_cheapest_fit_and_scales_out():
    small = size_all({"video_streams": 2, "video_gflops": 8.7}, A)
    assert small["recommended"] == "orin_nano_8gb" and small["recommended_units"] == 1
    huge = size_all({"video_streams": 120, "audio_streams": 120, "video_gflops": 28.6}, A)
    assert all(t["verdict"] != "fits" for t in huge["tiers"])
    assert huge["recommended_units"] >= 2


def test_bandwidth_matches_hand_calculation():
    s = {"video_streams": 1, "audio_streams": 0, "resolution": "1080p", "codec": "h265", "hours_per_day": 24,
         "events_per_hour_per_stream": 0, "data_eur_per_gb": 1.0}
    b = bandwidth(s, A, capex_usd=0, edge_power_w=0)
    gb = 3.2e6 / 8 * 24 * 3600 * 30 / 1e9  # 1036.8 GB
    assert b["raw_mbps"] == pytest.approx(3.2)
    assert b["raw_gb_month"] == pytest.approx(gb, rel=1e-4)
    assert b["raw_cost_eur_month"]["data"] == pytest.approx(gb, rel=1e-4)
    hb = A["events"]["heartbeat_bytes"] * 1.15 / 10 * 8 / 1e6
    assert b["edge_mbps"] == pytest.approx(hb, abs=1e-6)


def test_default_scenario_cuts_uplink_by_over_99_percent_and_pays_back():
    b = bandwidth({}, A)
    assert b["bandwidth_reduction"] > 0.99
    assert b["saving_eur_month"] > 0 and b["payback_months"] < 12


def test_no_payback_when_edge_saves_nothing():
    A2 = copy.deepcopy(A)
    A2["costs"].update(server_gpu_usd_per_hour=0, storage_usd_per_gb_month=0)
    b = bandwidth({"data_eur_per_gb": 0.0}, A2)
    assert b["saving_eur_month"] <= 0 and b["payback_months"] is None


def test_every_assumption_is_sourced():
    refs = set()
    for t in A["jetson_tiers"].values():
        refs |= set(t["sources"])
    refs |= set(A["costs"]["sources"]) | set(A["bitrates_mbps"]["sources"]) | set(A["audio"]["sources"])
    refs |= {p["source"] for p in list(A["model_presets"].values()) + list(A["audio_presets"].values()) if "source" in p}
    assert refs <= set(A["sources"]), refs - set(A["sources"])
    assert all(s["url"].startswith("https://") for s in A["sources"].values())


def _close(a, b, path=""):
    """Recursive equality; numbers may differ only in the last rounded digit (JS vs Python half-rounding)."""
    if isinstance(a, dict):
        assert set(a) == set(b), path
        for k in a:
            _close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f"{path}[{i}]")
    elif isinstance(a, (int, float)) and not isinstance(a, bool) and b is not None:
        assert a == pytest.approx(b, rel=1e-3, abs=0.11), path
    else:
        assert a == b, path


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_python_parity():
    scenarios = [{}, {"video_streams": 24, "audio_streams": 4, "video_gflops": 28.6, "precision": "fp16"},
                 {"video_streams": 3, "resolution": "2160p", "precision": "fp32", "super_mode": False, "codec": "h264"},
                 {"video_streams": 60, "video_gflops": 78.9, "events_per_hour_per_stream": 120, "data_eur_per_gb": 5.0}]
    js = """const C=require('./web/calc.js');const A=require('./jetson_sim/assumptions.json');
    const S=JSON.parse(process.argv[1]);console.log(JSON.stringify(S.map(s=>({size:C.sizeAll(s,A),bw:C.bandwidth(s,A)}))));"""
    out = json.loads(subprocess.check_output(["node", "-e", js, json.dumps(scenarios)]))
    for s, o in zip(scenarios, out):
        _close(o["size"], size_all(s, A))
        _close(o["bw"], bandwidth(s, A))
