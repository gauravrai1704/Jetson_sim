"""Sensor fusion, failure fallbacks, store-and-forward, event contract, edge->server integration."""
import socket

import numpy as np
import pytest

from jetson_sim.events import make_event, size_bytes, validate
from jetson_sim.fallback import LoadShedder, PrecisionLadder, SensorHealth
from jetson_sim.fusion import Debouncer, FusionEngine
from jetson_sim.synth import AUDIO_CLASSES, VIDEO_CLASSES
from jetson_sim.uplink import HttpUplink, StoreAndForward


def onehot(names, cls, p=0.9):
    v = [(1 - p) / (len(names) - 1)] * len(names)
    v[names.index(cls)] = p
    return v


def test_debouncer_needs_k_of_n():
    d = Debouncer(k=3, n=5)
    assert d.update("z", 2, 0.9) is None and d.update("z", 2, 0.9) is None
    assert d.update("z", 0, 0.9) is None
    assert d.update("z", 2, 0.8) == pytest.approx((0.9 + 0.9 + 0.8) / 3)
    assert Debouncer(k=1, n=1, min_conf=0.6).update("z", 2, 0.5) is None  # low confidence never confirms


def test_cross_modal_rule_fuses_with_noisy_or():
    eng = FusionEngine(cooldown_s=0)
    evs = []
    for k in range(3):
        evs += eng.ingest(100 + k * 0.1, "z1", "video", onehot(VIDEO_CLASSES, "spark", 0.8))
    for k in range(2):
        evs += eng.ingest(100.4 + k * 0.5, "z1", "audio", onehot(AUDIO_CLASSES, "impact", 0.7))
    fused = [e for e in evs if e["source"] == "fused"]
    assert fused and fused[0]["type"] == "electrical_arc_fault" and fused[0]["severity"] == "critical"
    assert fused[0]["confidence"] == pytest.approx(1 - (1 - 0.8) * (1 - 0.7), abs=1e-3)
    assert all(not validate(e) for e in evs)


def test_cooldown_reports_a_persisting_situation_once():
    eng = FusionEngine(cooldown_s=30)
    n = sum(len(eng.ingest(t / 15, "z", "video", onehot(VIDEO_CLASSES, "intrusion"))) for t in range(15 * 20))
    assert n == 1 and eng.stats["suppressed_cooldown"] > 100


def test_degraded_partner_modality_is_flagged_and_discounted():
    eng = FusionEngine(cooldown_s=0)
    eng.set_degraded("z", "video")
    evs = []
    for k in range(2):
        evs += eng.ingest(k * 0.5, "z", "audio", onehot(AUDIO_CLASSES, "leak", 0.9))
    assert evs[0]["degraded"] == ["video"] and evs[0]["confidence"] == pytest.approx(0.9 * 0.85, abs=1e-3)


def test_precision_ladder_escalates_only_on_drift():
    ok = PrecisionLadder(min_samples=50)
    assert all(ok.record(1, 1) is None for _ in range(300)) and ok.precision == "int8"
    bad = PrecisionLadder(min_samples=50, min_agreement=0.9)
    rng = np.random.default_rng(0)
    changes = [bad.record(int(rng.integers(5)), 1) for _ in range(400)]
    assert [c for c in changes if c] == ["fp16", "fp32"] and bad.precision == "fp32"
    with pytest.raises(RuntimeError):
        bad.on_load_failure()


def test_load_shedder_degrades_and_recovers_with_hysteresis():
    s = LoadShedder(budget_ms=40, window=20, recover_windows=2)
    for _ in range(20):
        s.record_latency(60)
    assert s.level >= 1 and s.stride == 2
    for _ in range(200):
        s.record_latency(5)
    assert s.level == 0
    assert s.record_temp(96) == 2
    assert s.active_streams({"a": 2, "b": 1, "c": 2}) == ["a", "c"]  # lowest priority shed
    for _ in range(200):
        s.record_latency(5)
    assert s.level == 2, "thermal state pins the level even when latency is fine"


def test_sensor_health_detects_camera_and_mic_failures():
    h = SensorHealth(frozen_frames=5)
    assert h.check_video(0, np.zeros((96, 96)), None) == "camera_blind"
    assert h.check_video(0, np.ones((96, 96)), None) == "camera_saturated"
    f = np.full((96, 96), 0.4)
    res = [h.check_video(1, f, f) for _ in range(6)]
    assert res[-1] == "camera_frozen" and res[0] is None
    assert SensorHealth.check_audio(np.zeros(16000)) == "mic_dead"
    assert SensorHealth.check_audio(np.ones(16000)) == "mic_clipping"
    assert SensorHealth.check_audio(0.1 * np.sin(np.arange(16000))) is None


def _ev(i, sev="low"):
    return make_event(device_id="d", zone="z", source="video", type=f"t{i}", severity=sev, confidence=0.5, ts=i)


def test_store_and_forward_keeps_order_across_outage():
    q = StoreAndForward()
    for i in range(10):
        q.push(_ev(i))
    got, online = [], {"up": False}
    send = lambda b: online["up"] and (got.extend(e["ts"] for e in b) or True)  # noqa: E731
    assert q.drain(send, batch=3) == 0 and len(q) == 10
    online["up"] = True
    assert q.drain(send, batch=3) == 10 and got == list(range(10)) and q.bytes == 0


def test_store_and_forward_evicts_least_severe_first():
    q = StoreAndForward(max_items=5)
    q.push(_ev(0, "critical"))
    for i in range(1, 20):
        q.push(_ev(i, "info" if i % 2 else "medium"))
    sev = [e["severity"] for e, _ in q.q]
    assert len(q) == 5 and "critical" in sev and "info" not in sev and q.evicted == 15


def test_event_contract_validation():
    e = _ev(1)
    assert validate(e) == [] and 120 < size_bytes(e) < 600
    assert any("severity" in m for m in validate({**e, "severity": "panic"}))
    assert any("confidence" in m for m in validate({**e, "confidence": 1.5}))
    assert any("missing" in m for m in validate({k: v for k, v in e.items() if k != "zone"}))
    assert any("unknown" in m for m in validate({**e, "password": "x"}))


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def test_edge_to_server_roundtrip_with_outage():
    from jetson_sim.server import serve
    port = _free_port()
    httpd, store = serve(port=port, background=True)
    try:
        up = HttpUplink(f"http://127.0.0.1:{port}")
        up.online = False
        assert up.send([_ev(1, "critical"), _ev(2)]) == 0 and len(up.buffer) == 2
        up.online = True
        assert up.send([_ev(3)]) == 3
        st = store.stats()
        assert st["events"] == 3 and st["by_severity"]["critical"] == 1 and st["bytes_in"] == up.bytes_sent
        up.send([{"schema": "1.0", "bogus": True}])
        assert store.stats()["rejected"] == 1
    finally:
        httpd.shutdown()


def test_live_demo_detects_scripted_incident_end_to_end(models_dir, tmp_path):
    from jetson_sim import demo
    s = demo.run(duration=16, speed=0, port=_free_port(), models_dir=models_dir, out_dir=str(tmp_path), quiet=True)
    assert "electrical_arc_fault" in s["fused_situations"]
    assert s["reduction_factor"] > 1000
    assert (tmp_path / "demo_events.jsonl").exists()
