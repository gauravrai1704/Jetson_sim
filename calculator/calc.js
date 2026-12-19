/* Jetson sizing + bandwidth/cost estimator — identical maths to jetson_sim/calculator.py.
 * UMD: works in the browser (window.JetsonCalc) and in Node (parity test). */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.JetsonCalc = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  const TIERS = ["orin_nano_8gb", "orin_nx_16gb", "agx_orin_64gb"];
  const DEFAULT_SCENARIO = {
    video_streams: 8, resolution: "1080p", camera_fps: 15, analytics_fps: 15,
    video_gflops: 0.1304, video_model_mb: 0.83,
    audio_streams: 8, audio_windows_per_s: 2, audio_gflops: 0.0063,
    precision: "int8", super_mode: true,
    codec: "h265", audio_codec: "opus", hours_per_day: 24,
    events_per_hour_per_stream: 6, snapshot_fraction: null, efficiency: null, data_eur_per_gb: null,
  };
  const r = (x, n) => { const f = Math.pow(10, n); return Math.round(x * f) / f; };
  // Python's round() is banker's rounding only at exact .5 — irrelevant at these precisions.
  function sc(s) {
    const out = Object.assign({}, DEFAULT_SCENARIO);
    for (const k in (s || {})) if (s[k] !== null && s[k] !== undefined) out[k] = s[k];
    return out;
  }

  function tierPeakTflops(t, prec, A, superMode) {
    const cm = A.compute_model;
    const tops = superMode ? t.int8_tops_sparse : t.int8_tops_sparse_legacy;
    const denseInt8 = tops * cm.sparse_to_dense;
    if (prec === "int8") return denseInt8;
    if (prec === "fp16") return denseInt8 * cm.fp16_vs_int8_dense;
    const clock = t.gpu_clock_ghz * ((superMode || t.int8_tops_sparse === t.int8_tops_sparse_legacy)
      ? 1.0 : t.int8_tops_sparse_legacy / t.int8_tops_sparse);
    return t.gpu_cuda_cores * 2 * clock / 1000.0;
  }

  function sizeTier(key, scenario, A) {
    const s = sc(scenario);
    const t = A.jetson_tiers[key], cm = A.compute_model, mm = A.memory_model;
    const prec = s.precision;
    const eff = s.efficiency !== null && s.efficiency !== undefined ? s.efficiency : cm.efficiency[prec];
    const peak = tierPeakTflops(t, prec, A, s.super_mode);
    const effective = peak * eff;
    const [w, h] = A.resolutions[s.resolution];
    const bpp = { fp32: 4, fp16: 2, int8: 1 }[prec];
    function need(nv, na) {
      const req = (nv * s.analytics_fps * s.video_gflops + na * s.audio_windows_per_s * s.audio_gflops) / 1000.0;
      const mem = mm.os_jetpack_gb + mm.runtime_ctx_gb + 2 * s.video_model_mb * bpp / 4 / 1024
        + nv * w * h * 1.5 * mm.decode_surfaces_per_stream / Math.pow(2, 30)
        + mm.activation_mb_per_inference * Math.min(Math.max(nv, 1), 16) / 1024;
      const dec = nv * w * h * s.camera_fps / (t.nvdec_1080p30_equiv * 1920 * 1080 * 30);
      return [req / effective, mem / t.ram_gb, dec, req, mem];
    }
    const [cu, mu, du, req, mem] = need(s.video_streams, s.audio_streams);
    const worst = Math.max(cu, mu, du);
    const hr = cm.headroom_target;
    const verdict = worst <= hr ? "fits" : worst <= 1.0 ? "tight" : "exceeds";
    const ratio = s.video_streams ? s.audio_streams / s.video_streams : 1.0;
    let maxStreams = 0;
    for (let n = 1; n <= 512; n++) {
      const [c2, m2, d2] = need(n, Math.round(n * ratio));
      if (Math.max(c2, m2, d2) > hr) break;
      maxStreams = n;
    }
    const utils = [cu, mu, du];
    const bottleneck = ["compute", "memory", "decode"][utils.indexOf(worst)];
    const power = t.power_min_w + (t.power_max_w - t.power_min_w) * Math.min(1.0, Math.max(cu, du * 0.5));
    return {
      tier: key, label: t.label, precision: prec, peak_tflops: r(peak, 3), effective_tflops: r(effective, 3),
      required_tflops: r(req, 4), compute_util: r(cu, 4), memory_gb: r(mem, 3), memory_util: r(mu, 4),
      decode_util: r(du, 4), bottleneck, verdict, max_streams: maxStreams, est_power_w: r(power, 1),
      price_usd: t.price_usd, usd_per_stream_capacity: maxStreams ? r(t.price_usd / maxStreams, 1) : null,
      units_needed: Math.max(1, Math.ceil(worst / hr)),
    };
  }

  function sizeAll(scenario, A) {
    const rows = TIERS.map((k) => sizeTier(k, scenario, A));
    const fits = rows.filter((x) => x.verdict === "fits");
    let rec, units;
    if (fits.length) { rec = fits.reduce((a, b) => (b.price_usd < a.price_usd ? b : a)); units = 1; }
    else { rec = rows.reduce((a, b) => (b.units_needed * b.price_usd < a.units_needed * a.price_usd ? b : a)); units = rec.units_needed; }
    return { tiers: rows, recommended: rec.tier, recommended_units: units, capex_usd: rec.price_usd * units };
  }

  function bandwidth(scenario, A, capexUsd, units, edgePowerW) {
    units = units === undefined ? 1 : units;
    const s = sc(scenario);
    const ev = A.events, co = A.costs;
    const secs = s.hours_per_day * 3600 * 30;
    const rawV = s.video_streams * A.bitrates_mbps[s.resolution][s.codec];
    const rawA = s.audio_streams * A.audio[s.audio_codec + "_kbps"] / 1000;
    const rawMbps = rawV + rawA;
    const snap = s.snapshot_fraction === null || s.snapshot_fraction === undefined ? ev.snapshot_fraction : s.snapshot_fraction;
    const eps = s.events_per_hour_per_stream * Math.max(s.video_streams, 1) / 3600;
    const edgeBps = eps * ev.bytes_per_event * (1 + ev.protocol_overhead) + eps * snap * ev.snapshot_kb * 1024
      + units * ev.heartbeat_bytes * (1 + ev.protocol_overhead) / ev.heartbeat_period_s;
    const edgeMbps = edgeBps * 8 / 1e6;
    const gb = (mbps) => mbps * 1e6 / 8 * secs / 1e9;
    const rawGb = gb(rawMbps), edgeGb = gb(edgeMbps);
    const hours = s.hours_per_day * 30;
    const fx = co.usd_to_eur;
    const dataPrice = s.data_eur_per_gb === null || s.data_eur_per_gb === undefined ? co.data_eur_per_gb : s.data_eur_per_gb;
    if (edgePowerW === undefined || edgePowerW === null || capexUsd === undefined || capexUsd === null) {
      const sz = sizeAll(s, A);
      const rec = sz.tiers.find((t) => t.tier === sz.recommended);
      if (capexUsd === undefined || capexUsd === null) capexUsd = sz.capex_usd;
      if (edgePowerW === undefined || edgePowerW === null) edgePowerW = rec.est_power_w * sz.recommended_units;
    }
    const gpus = s.video_streams ? Math.ceil(s.video_streams / co.server_gpu_streams_capacity) : 0;
    const rawCost = {
      data: rawGb * dataPrice, server_compute: gpus * co.server_gpu_usd_per_hour * hours * fx,
      storage: rawGb * co.retention_days / 30 * co.storage_usd_per_gb_month * fx,
    };
    const edgeCost = {
      data: edgeGb * dataPrice, server_compute: co.server_cpu_usd_per_hour_events * hours * fx,
      storage: edgeGb * co.retention_days / 30 * co.storage_usd_per_gb_month * fx,
      edge_energy: edgePowerW / 1000 * hours * co.energy_eur_per_kwh,
    };
    const sum = (o) => Object.values(o).reduce((a, b) => a + b, 0);
    const rawTotal = sum(rawCost), edgeTotal = sum(edgeCost);
    const capexEur = capexUsd * fx;
    const saving = rawTotal - edgeTotal;
    const rd = (o) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, r(v, 2)]));
    return {
      raw_mbps: r(rawMbps, 4), edge_mbps: r(edgeMbps, 6), events_per_s: r(eps, 5),
      raw_gb_month: r(rawGb, 2), edge_gb_month: r(edgeGb, 4),
      bandwidth_reduction: rawMbps ? r(1 - edgeMbps / rawMbps, 6) : 0.0,
      reduction_factor: edgeMbps ? r(rawMbps / edgeMbps, 1) : null,
      raw_cost_eur_month: rd(rawCost), edge_cost_eur_month: rd(edgeCost),
      raw_total_eur_month: r(rawTotal, 2), edge_total_eur_month: r(edgeTotal, 2),
      saving_eur_month: r(saving, 2), edge_capex_eur: r(capexEur, 2),
      payback_months: saving > 0 ? r(capexEur / saving, 2) : null,
      tco_3y_raw_eur: r(36 * rawTotal, 2), tco_3y_edge_eur: r(capexEur + 36 * edgeTotal, 2),
      server_gpus_raw: gpus, uplink_required_mbps_raw: r(rawMbps * 1.3, 2),
      uplink_required_mbps_edge: r(edgeMbps * 1.3 + ev.snapshot_kb * 8.192 / 1000, 4),
    };
  }

  return { TIERS, DEFAULT_SCENARIO, tierPeakTflops, sizeTier, sizeAll, bandwidth };
});
