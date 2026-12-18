/* UI for the Jetson sizing / bandwidth calculator, benchmark viewer and live feed. Vanilla JS, no deps. */
(function () {
  "use strict";
  const D = window.JETSON_DATA || {};
  const A = JSON.parse(JSON.stringify(D.assumptions));
  const C = window.JetsonCalc;
  const $ = (id) => document.getElementById(id);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const fmt = (x, d = 0) => (x === null || x === undefined || isNaN(x)) ? "–" : Number(x).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d });
  const pct = (x, d = 0) => fmt(100 * x, d) + "%";
  const eur = (x) => "€" + fmt(x, x < 100 ? 2 : 0);
  const TIER_COLORS = ["--s1", "--s2", "--s3"];
  const ICON = { fits: "✓", tight: "!", exceeds: "✕" };

  // ------------------------------------------------------------------ tabs
  document.querySelectorAll("nav [role=tab]").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll("nav [role=tab]").forEach((x) => x.setAttribute("aria-selected", x === b));
    document.querySelectorAll("section[role=tabpanel]").forEach((s) => s.classList.toggle("active", s.id === b.dataset.tab));
    history.replaceState(null, "", "#" + b.dataset.tab);
    if (b.dataset.tab === "live") startLive();
    requestAnimationFrame(render);
  }));

  // ------------------------------------------------------------------ tiny SVG chart kit
  const NS = "http://www.w3.org/2000/svg";
  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function niceMax(v) { if (v <= 0) return 1; const p = Math.pow(10, Math.floor(Math.log10(v))); const m = v / p; return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p; }
  function tipFor(box) { let t = box.querySelector(".tip"); if (!t) { t = document.createElement("div"); t.className = "tip"; box.appendChild(t); } return t; }
  function legend(id, items) { $(id).innerHTML = items.map(([n, c, dash]) => `<span><i style="background:${css(c)};${dash ? "height:0;border-top:2px dashed " + css(c) + ";background:none" : ""}"></i>${n}</span>`).join(""); }

  /** Line chart: series [{name,color,points:[[x,y]],dash}] ; opts {xlab,ylab,xs (categorical x values), yfmt, ref:{y,label}} */
  function lineChart(box, series, o) {
    box.querySelectorAll("svg").forEach((s) => s.remove());
    const W = Math.max(320, box.clientWidth || 420), H = 240, m = { l: 50, r: 14, t: 12, b: 34 };
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria || "" }, box);
    const xs = o.xs, xi = (x) => m.l + (xs.length === 1 ? 0.5 : xs.indexOf(x) / (xs.length - 1)) * (W - m.l - m.r);
    const ymax = niceMax(Math.max(...series.flatMap((s) => s.points.map((p) => p[1])), o.ref ? o.ref.y : 0) * 1.05);
    const y = (v) => H - m.b - v / ymax * (H - m.t - m.b);
    for (let i = 0; i <= 4; i++) {
      const v = ymax * i / 4;
      el("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: css("--grid"), "stroke-width": 1 }, svg);
      el("text", { x: m.l - 6, y: y(v) + 4, "text-anchor": "end", "font-size": 10.5, fill: css("--ink-2") }, svg).textContent = (o.yfmt || fmt)(v);
    }
    xs.forEach((x) => { el("text", { x: xi(x), y: H - m.b + 15, "text-anchor": "middle", "font-size": 10.5, fill: css("--ink-2") }, svg).textContent = x; });
    if (o.xlab) el("text", { x: (W + m.l) / 2, y: H - 3, "text-anchor": "middle", "font-size": 11, fill: css("--ink-2") }, svg).textContent = o.xlab;
    if (o.ref) {
      el("line", { x1: m.l, x2: W - m.r, y1: y(o.ref.y), y2: y(o.ref.y), stroke: css("--crit"), "stroke-dasharray": "4 4", "stroke-width": 1.5 }, svg);
      el("text", { x: W - m.r, y: y(o.ref.y) - 5, "text-anchor": "end", "font-size": 10.5, fill: css("--ink-2") }, svg).textContent = o.ref.label;
    }
    series.forEach((s) => {
      const d = s.points.map((p, i) => (i ? "L" : "M") + xi(p[0]).toFixed(1) + "," + y(p[1]).toFixed(1)).join("");
      el("path", { d, fill: "none", stroke: css(s.color), "stroke-width": 2, "stroke-dasharray": s.dash ? "5 4" : "none", "stroke-linejoin": "round" }, svg);
      s.points.forEach((p) => el("circle", { cx: xi(p[0]), cy: y(p[1]), r: 4, fill: css(s.color), stroke: "#fff", "stroke-width": 2 }, svg));
    });
    // crosshair + tooltip
    const tip = tipFor(box);
    const cross = el("line", { y1: m.t, y2: H - m.b, stroke: css("--ink-2"), "stroke-width": 1, opacity: 0 }, svg);
    const hit = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", (ev) => {
      const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) / r.width * W;
      let best = xs[0]; xs.forEach((x) => { if (Math.abs(xi(x) - px) < Math.abs(xi(best) - px)) best = x; });
      cross.setAttribute("x1", xi(best)); cross.setAttribute("x2", xi(best)); cross.setAttribute("opacity", .5);
      tip.innerHTML = `<b>${o.xname || ""}${best}</b><br>` + series.map((s) => { const p = s.points.find((q) => q[0] === best); return p ? `<span style="color:${css(s.color)}">■</span> ${s.name}: ${(o.tfmt || o.yfmt || fmt)(p[1])}` : ""; }).join("<br>");
      tip.style.opacity = 1; tip.style.left = Math.min(xi(best) / W * r.width + 12, r.width - 150) + "px"; tip.style.top = "8px";
    });
    hit.addEventListener("mouseleave", () => { tip.style.opacity = 0; cross.setAttribute("opacity", 0); });
  }

  /** Grouped / stacked horizontal-free vertical bars. groups:[{label, parts:[{name,color,v}]}], stacked */
  function barChart(box, groups, o) {
    box.querySelectorAll("svg").forEach((s) => s.remove());
    const W = Math.max(320, box.clientWidth || 420), H = 240, m = { l: 50, r: 10, t: 16, b: 34 };
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria || "" }, box);
    const tot = groups.map((g) => o.stacked ? g.parts.reduce((a, p) => a + p.v, 0) : Math.max(...g.parts.map((p) => p.v)));
    const ymax = o.ymax || niceMax(Math.max(...tot) * 1.05);
    const y = (v) => H - m.b - v / ymax * (H - m.t - m.b);
    for (let i = 0; i <= 4; i++) {
      const v = ymax * i / 4;
      el("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: css("--grid") }, svg);
      el("text", { x: m.l - 6, y: y(v) + 4, "text-anchor": "end", "font-size": 10.5, fill: css("--ink-2") }, svg).textContent = (o.yfmt || fmt)(v);
    }
    const gw = (W - m.l - m.r) / groups.length, tip = tipFor(box);
    groups.forEach((g, gi) => {
      const x0 = m.l + gi * gw + gw * 0.18, bw = gw * 0.64;
      el("text", { x: x0 + bw / 2, y: H - m.b + 15, "text-anchor": "middle", "font-size": 10.5, fill: css("--ink-2") }, svg).textContent = g.label;
      let acc = 0;
      g.parts.forEach((p, pi) => {
        let x, w, y0, y1;
        if (o.stacked) { x = x0; w = bw; y0 = y(acc); acc += p.v; y1 = y(acc); }
        else { w = (bw - 2 * (g.parts.length - 1)) / g.parts.length; x = x0 + pi * (w + 2); y0 = y(0); y1 = y(p.v); }
        const hgt = Math.max(0, y0 - y1 - (o.stacked && p.v > 0 ? 2 : 0));
        const r = el("rect", { x, y: y1, width: w, height: hgt, rx: 3, fill: css(p.color) }, svg);
        if (!o.stacked && o.labels) el("text", { x: x + w / 2, y: y1 - 4, "text-anchor": "middle", "font-size": 10, fill: css("--ink") }, svg).textContent = (o.lfmt || fmt)(p.v);
        r.addEventListener("mousemove", (ev) => {
          const b = svg.getBoundingClientRect();
          tip.innerHTML = `<b>${g.label}</b><br><span style="color:${css(p.color)}">■</span> ${p.name}: ${(o.tfmt || o.yfmt || fmt)(p.v)}`;
          tip.style.opacity = 1; tip.style.left = Math.min(ev.clientX - b.left + 12, b.width - 160) + "px"; tip.style.top = (ev.clientY - b.top - 10) + "px";
        });
        r.addEventListener("mouseleave", () => { tip.style.opacity = 0; });
      });
      if (o.stacked && o.totals) el("text", { x: x0 + bw / 2, y: y(acc) - 5, "text-anchor": "middle", "font-size": 11, "font-weight": 700, fill: css("--ink") }, svg).textContent = (o.lfmt || fmt)(acc);
    });
  }

  function hero(v, l, d) { return `<div class="card hero"><span class="v">${v}</span><span class="l">${l}</span>${d ? `<span class="d">${d}</span>` : ""}</div>`; }
  function meter(name, u, hr) {
    const cls = u > 1 ? "over" : u > hr ? "near" : "";
    return `<div class="meter"><div class="row"><span>${name}</span><b>${pct(u, u < 0.1 ? 1 : 0)}</b></div>
      <div class="track"><div class="fill ${cls}" style="width:${Math.min(100, u * 100)}%"></div><div class="mark" style="left:${hr * 100}%" title="headroom target"></div></div></div>`;
  }

  // ------------------------------------------------------------------ inputs / state
  const bench = D.bench, models = D.models || (bench && bench.meta.models);
  const sel = $("model");
  Object.entries(A.model_presets).forEach(([k, p]) => {
    const g = p.from_bench && models ? models.video.gflops : p.gflops;
    sel.add(new Option(`${p.label} — ${fmt(g, g < 1 ? 3 : 1)} GFLOP`, k));
  });
  sel.value = "yolov8n_640";
  const link = $("link");
  Object.entries(A.costs.link_profiles).forEach(([k, p]) => link.add(new Option(`${p.label} (€${p.eur_per_gb}/GB)`, k, k === "fibre_vpn", k === "fibre_vpn")));
  let prec = "int8";
  document.querySelectorAll("#prec button").forEach((b) => b.addEventListener("click", () => {
    prec = b.dataset.v; document.querySelectorAll("#prec button").forEach((x) => x.setAttribute("aria-pressed", x === b)); $("eff").value = A.compute_model.efficiency[prec]; render();
  }));
  $("eff").value = A.compute_model.efficiency.int8; $("hr").value = A.compute_model.headroom_target;
  $("prices").innerHTML = C.TIERS.map((k) => `<label class="f">${A.jetson_tiers[k].label.replace("Jetson ", "")} USD <input type="number" data-price="${k}" value="${A.jetson_tiers[k].price_usd}" step="10"></label>`).join("");
  document.querySelectorAll("input,select").forEach((i) => i.addEventListener("input", render));
  $("bpe").textContent = fmt(bench ? bench.events.bytes_mean : A.events.bytes_per_event);
  if (bench) A.events.bytes_per_event = Math.round(bench.events.bytes_mean);

  function scenario() {
    const preset = A.model_presets[sel.value];
    return {
      video_streams: +$("vs").value, audio_streams: +$("as").value, resolution: $("res").value,
      camera_fps: +$("fps").value, analytics_fps: Math.min(+$("afps").value, +$("fps").value),
      video_gflops: preset.from_bench && models ? models.video.gflops : preset.gflops,
      video_model_mb: models ? models.video.fp32_bytes / 1e6 : 0.83,
      audio_gflops: models ? models.audio.gflops : 0.0063,
      precision: prec, super_mode: $("super").checked, efficiency: +$("eff").value,
      codec: $("codec").value, audio_codec: $("acodec").value, events_per_hour_per_stream: +$("eph").value,
      snapshot_fraction: +$("snap").value, hours_per_day: +$("hpd").value,
      data_eur_per_gb: A.costs.link_profiles[link.value].eur_per_gb,
    };
  }

  // ------------------------------------------------------------------ render
  function render() {
    A.compute_model.headroom_target = +$("hr").value || 0.75;
    document.querySelectorAll("[data-price]").forEach((i) => { A.jetson_tiers[i.dataset.price].price_usd = +i.value; });
    [["vs", ""], ["as", ""], ["fps", ""], ["afps", ""], ["eph", ""], ["hpd", " h"]].forEach(([k, u]) => { $("o-" + k).textContent = $(k).value + u; });
    $("o-snap").textContent = pct(+$("snap").value);
    const s = scenario(), sz = C.sizeAll(s, A), hr = A.compute_model.headroom_target;
    const rec = sz.tiers.find((t) => t.tier === sz.recommended);
    // tiers
    $("tiers").innerHTML = sz.tiers.map((t) => `
      <div class="card tier ${t.tier === sz.recommended ? "rec" : ""}">${t.tier === sz.recommended ? `<span class="badge-rec">${sz.recommended_units > 1 ? sz.recommended_units + " × " : ""}recommended</span>` : ""}
        <h2>${t.label.replace("Jetson ", "")}</h2>
        <span class="status ${t.verdict}">${ICON[t.verdict]} ${t.verdict}</span> <span class="small muted">bottleneck: ${t.bottleneck}</span>
        ${meter("Compute", t.compute_util, hr)}${meter("Memory", t.memory_util, hr)}${meter("NVDEC decode", t.decode_util, hr)}
        <div class="kv small" style="margin-top:8px">
          <span>Effective ${t.precision.toUpperCase()}</span><b>${fmt(t.effective_tflops, 1)} TFLOPS</b>
          <span>Workload</span><b>${fmt(t.required_tflops * 1000, 1)} GFLOP/s</b>
          <span>Memory</span><b>${fmt(t.memory_gb, 1)} / ${A.jetson_tiers[t.tier].ram_gb} GB</b>
          <span>Max streams</span><b>${t.max_streams}</b>
          <span>Est. power</span><b>${fmt(t.est_power_w, 0)} W</b>
          <span>Price</span><b>$${fmt(t.price_usd)} · $${fmt(t.usd_per_stream_capacity)}/stream</b>
        </div></div>`).join("");
    // capacity chart: max streams per tier across precisions
    const precs = ["fp32", "fp16", "int8"];
    const groups = precs.map((p) => ({ label: p.toUpperCase(), parts: C.TIERS.map((k, i) => ({ name: A.jetson_tiers[k].label.replace("Jetson ", ""), color: TIER_COLORS[i], v: C.sizeTier(k, Object.assign({}, s, { precision: p, efficiency: A.compute_model.efficiency[p] }), A).max_streams })) }));
    legend("cap-legend", C.TIERS.map((k, i) => [A.jetson_tiers[k].label.replace("Jetson ", ""), TIER_COLORS[i]]));
    barChart($("cap-chart"), groups, { labels: true, aria: "Max sustainable streams per tier and precision", tfmt: (v) => v + " streams" });
    // bandwidth
    const bw = C.bandwidth(s, A, sz.capex_usd, sz.recommended_units, rec.est_power_w * sz.recommended_units);
    $("bw-heroes").innerHTML = hero(bw.reduction_factor ? fmt(bw.reduction_factor) + "×" : "–", "less uplink traffic", pct(bw.bandwidth_reduction, 3) + " reduction")
      + hero(fmt(bw.raw_mbps, 1) + " → " + fmt(bw.edge_mbps * 1000, 1), "Mbit/s raw → kbit/s events", "uplink sized for " + fmt(bw.uplink_required_mbps_edge, 2) + " Mbit/s peak")
      + hero(eur(bw.saving_eur_month), "saved per month", eur(bw.raw_total_eur_month) + " → " + eur(bw.edge_total_eur_month))
      + hero(bw.payback_months === null ? "n/a" : (bw.payback_months < 1 ? fmt(bw.payback_months * 30, 0) + " days" : fmt(bw.payback_months, 1) + " mo"), "hardware payback", `${sz.recommended_units} × ${rec.label.replace("Jetson ", "")}`);
    const comps = [["data", "Network data", "--s1"], ["server_compute", "Server compute", "--s2"], ["storage", "Storage", "--s3"], ["edge_energy", "Edge energy", "--ink-2"]];
    legend("cost-legend", comps.map(([, n, c]) => [n, c]));
    barChart($("cost-chart"), [
      { label: "Raw streams", parts: comps.map(([k, n, c]) => ({ name: n, color: c, v: bw.raw_cost_eur_month[k] || 0 })) },
      { label: "Edge events", parts: comps.map(([k, n, c]) => ({ name: n, color: c, v: bw.edge_cost_eur_month[k] || 0 })) },
    ], { stacked: true, totals: true, yfmt: (v) => "€" + fmt(v), tfmt: (v) => "€" + fmt(v, 2), lfmt: (v) => "€" + fmt(v), aria: "Monthly cost raw vs edge" });
    $("cost-table").innerHTML = `<table><tr><th>Component</th><th>Raw</th><th>Edge</th></tr>${comps.map(([k, n]) => `<tr><td>${n}</td><td>${eur(bw.raw_cost_eur_month[k] || 0)}</td><td>${eur(bw.edge_cost_eur_month[k] || 0)}</td></tr>`).join("")}
      <tr><td><b>Total / month</b></td><td><b>${eur(bw.raw_total_eur_month)}</b></td><td><b>${eur(bw.edge_total_eur_month)}</b></td></tr>
      <tr><td>Data volume / month</td><td>${fmt(bw.raw_gb_month)} GB</td><td>${fmt(bw.edge_gb_month, 2)} GB</td></tr>
      <tr><td>Server GPUs</td><td>${bw.server_gpus_raw}</td><td>0 (CPU event service)</td></tr></table>`;
    const months = [0, 6, 12, 18, 24, 30, 36];
    legend("tco-legend", [["Raw streams to central GPU server", "--s1"], ["Edge events (incl. Jetson capex)", "--s2"]]);
    lineChart($("tco-chart"), [
      { name: "Raw streams", color: "--s1", points: months.map((mo) => [mo, bw.raw_total_eur_month * mo]) },
      { name: "Edge events", color: "--s2", points: months.map((mo) => [mo, bw.edge_capex_eur + bw.edge_total_eur_month * mo]) },
    ], { xs: months, xlab: "months", xname: "month ", yfmt: (v) => "€" + (v >= 1000 ? fmt(v / 1000, 0) + "k" : fmt(v)), tfmt: (v) => "€" + fmt(v), aria: "36-month cumulative cost" });
    $("tco-note").textContent = `3-year TCO: raw €${fmt(bw.tco_3y_raw_eur)} vs edge €${fmt(bw.tco_3y_edge_eur)} (${pct(1 - bw.tco_3y_edge_eur / bw.tco_3y_raw_eur)} lower). Raw path assumes ${A.costs.server_gpu_streams_capacity} streams per cloud GPU (g5.xlarge).`;
    renderOverview(sz, bw, rec);
  }

  function renderOverview(sz, bw, rec) {
    if (!bench) { $("heroes").innerHTML = hero("–", "run `python -m jetson_sim bench`"); return; }
    const a = bench.accuracy, sp = bench.int8_vs_fp32, best = Object.values(sp).reduce((x, y) => (y.inference_speedup_p50 > x.inference_speedup_p50 ? y : x));
    const mm = bench.meta.models.video;
    $("heroes").innerHTML =
      hero(pct(a.video.int8.clean.acc, 1) + " / " + pct(a.video.fp32.clean.acc, 1), "video accuracy INT8 / FP32", `Δ ${fmt(100 * a.video.delta_acc_clean, 1)} pts · agreement ${pct(a.video.agreement_clean, 1)}`)
      + hero(fmt(mm.fp32_bytes / mm.int8_bytes, 1) + "×", "smaller INT8 model", `${fmt(mm.fp32_bytes / 1e3)} kB → ${fmt(mm.int8_bytes / 1e3)} kB · up to ${fmt(best.inference_speedup_p50, 2)}× faster on host CPU`)
      + hero(fmt(bw.reduction_factor) + "×", "less uplink vs raw streams", `${fmt(bw.raw_gb_month)} GB → ${fmt(bw.edge_gb_month, 2)} GB per month`)
      + hero(`${sz.recommended_units > 1 ? sz.recommended_units + "× " : ""}${rec.label.replace("Jetson ", "").replace(" (Super)", "")}`, "cheapest tier that fits (sizing tab)", `${eur(bw.saving_eur_month)}/month saved`);
    const h = bench.meta.host;
    $("hostkv").innerHTML = [["Host CPU", h.cpu], ["Cores / threads", h.logical_cores + " / " + h.threads], ["ONNX Runtime", h.onnxruntime + " (" + h.provider + ")"], ["Benchmark date", h.date]]
      .map(([k, v]) => `<span>${k}</span><b>${v}</b>`).join("");
    if (D.demo) {
      const d = D.demo;
      $("hostkv").innerHTML += `<span>Last live demo</span><b>${d.events} events, ${d.fused_situations.length} fused situations, ${fmt(d.reduction_factor)}× less uplink</b>`;
    }
    renderBench();
  }

  function renderBench() {
    if (!bench) return;
    const runs = bench.runs.filter((r) => !r.gating), streams = [...new Set(runs.map((r) => r.n_video))].sort((a, b) => a - b);
    const ser = (p, f) => streams.map((n) => { const r = runs.find((x) => x.precision === p && x.n_video === n); return [n, f(r)]; });
    legend("fps-legend", [["FP32", "--s1"], ["INT8", "--s2"]]);
    lineChart($("fps-chart"), [{ name: "FP32", color: "--s1", points: ser("fp32", (r) => r.video_frames_per_s) }, { name: "INT8", color: "--s2", points: ser("int8", (r) => r.video_frames_per_s) }],
      { xs: streams, xlab: "concurrent video + audio streams", xname: "streams: ", aria: "Throughput vs streams" });
    legend("lat-legend", [["FP32", "--s1"], ["INT8", "--s2"]]);
    lineChart($("lat-chart"), [{ name: "FP32", color: "--s1", points: ser("fp32", (r) => r.tick_latency_ms.p95) }, { name: "INT8", color: "--s2", points: ser("int8", (r) => r.tick_latency_ms.p95) }],
      { xs: streams, xlab: "concurrent streams", xname: "streams: ", ref: { y: 66.7, label: "15 fps budget" }, tfmt: (v) => fmt(v, 1) + " ms", aria: "p95 latency vs streams" });
    const a = bench.accuracy;
    legend("acc-legend", [["FP32", "--s1"], ["INT8", "--s2"]]);
    barChart($("acc-chart"), ["video", "audio"].flatMap((m) => ["clean", "stressed"].map((c) => ({ label: `${m} ${c}`, parts: [{ name: "FP32", color: "--s1", v: a[m].fp32[c].acc }, { name: "INT8", color: "--s2", v: a[m].int8[c].acc }] }))),
      { ymax: 1, yfmt: (v) => pct(v), tfmt: (v) => pct(v, 1), labels: true, lfmt: (v) => fmt(100 * v, 0), aria: "Accuracy" });
    const sp = bench.int8_vs_fp32;
    const g = bench.runs.find((r) => r.gating && r.precision === "int8");
    $("bench-heroes").innerHTML = hero(pct(a.video.agreement_clean, 1), "FP32 ↔ INT8 top-1 agreement (video)", `audio ${pct(a.audio.agreement_clean, 1)}`)
      + hero(fmt(Math.max(...Object.values(sp).map((x) => x.inference_speedup_p50)), 2) + "×", "best INT8 inference speed-up (p50, host CPU)", "TensorRT INT8 on Orin tensor cores: see run_trt.sh")
      + hero(fmt(Math.max(...bench.runs.map((r) => r.video_frames_per_s))), "peak aggregate frames/s", g ? `motion gating skips ${pct(g.gated_fraction)} of inferences` : "")
      + hero(fmt(Math.max(...bench.runs.map((r) => r.rss_peak_mb))) + " MB", "peak process RAM (16 streams)", "fresh process per configuration");
    $("runs-table").innerHTML = `<table><tr><th>Precision</th><th>Streams</th><th>Gating</th><th>Frames/s</th><th>Inferences/s</th><th>p50 ms</th><th>p95 ms</th><th>p99 ms</th><th>Audio win ms</th><th>Peak RAM MB</th><th>Max fps/stream</th><th>RT @15fps</th></tr>`
      + bench.runs.map((r) => `<tr><td>${r.precision.toUpperCase()}</td><td>${r.n_video}+${r.n_audio}</td><td>${r.gating ? "on" : "off"}</td><td>${fmt(r.video_frames_per_s)}</td><td>${fmt(r.video_inferences_per_s)}</td><td>${fmt(r.tick_latency_ms.p50, 2)}</td><td>${fmt(r.tick_latency_ms.p95, 2)}</td><td>${fmt(r.tick_latency_ms.p99, 2)}</td><td>${r.audio_window_ms ? fmt(r.audio_window_ms.p50, 2) : "–"}</td><td>${fmt(r.rss_peak_mb, 1)}</td><td>${fmt(r.max_sustainable_fps_per_stream)}</td><td>${r.realtime_15fps ? "✓ yes" : "✕ no"}</td></tr>`).join("") + "</table>";
    const h = bench.meta.host;
    $("bench-meta").textContent = `${h.cpu} · ${h.threads} threads · ONNX Runtime ${h.onnxruntime} · ${bench.meta.ticks} ticks per config @ ${bench.meta.camera_fps} fps · ${h.date}. Accuracy on held-out seed ${bench.meta.test_seed}: video n=${a.video.n_samples}, audio n=${a.audio.n_samples}.`;
  }

  // ------------------------------------------------------------------ sources tab
  (function renderSources() {
    const t = A.jetson_tiers, keys = C.TIERS;
    const rows = [["INT8 TOPS (sparse, Super)", "int8_tops_sparse"], ["INT8 TOPS (pre-6.2)", "int8_tops_sparse_legacy"], ["CUDA / tensor cores", (x) => x.gpu_cuda_cores + " / " + x.gpu_tensor_cores], ["GPU clock GHz", "gpu_clock_ghz"], ["DLA", "dla_cores"], ["CPU", "cpu"], ["RAM GB", "ram_gb"], ["Mem BW GB/s", "mem_bw_gbs"], ["Power W", (x) => x.power_min_w + "–" + x.power_max_w], ["NVDEC (1080p30 eq.)", "nvdec_1080p30_equiv"], ["NVENC", (x) => x.nvenc ? "yes" : "no (CPU encode)"], ["Price USD (indicative)", "price_usd"]];
    $("tier-table").innerHTML = `<table><tr><th></th>${keys.map((k) => `<th>${t[k].label.replace("Jetson ", "")}</th>`).join("")}</tr>${rows.map(([n, f]) => `<tr><td>${n}</td>${keys.map((k) => `<td>${typeof f === "function" ? f(t[k]) : t[k][f]}</td>`).join("")}</tr>`).join("")}</table>`;
    const cm = A.compute_model, mm = A.memory_model, ev = A.events, co = A.costs;
    const ar = [["Sparse→dense TOPS", cm.sparse_to_dense], ["FP16 vs INT8 dense", cm.fp16_vs_int8_dense], ["Efficiency INT8/FP16/FP32", `${cm.efficiency.int8} / ${cm.efficiency.fp16} / ${cm.efficiency.fp32}`], ["Headroom target", cm.headroom_target],
      ["JetPack/OS baseline", mm.os_jetpack_gb + " GB"], ["CUDA/TensorRT context", mm.runtime_ctx_gb + " GB"], ["Decode surfaces / stream", mm.decode_surfaces_per_stream + " × NV12"],
      ["1080p bitrate H.264 / H.265", A.bitrates_mbps["1080p"].h264 + " / " + A.bitrates_mbps["1080p"].h265 + " Mbit/s"], ["Audio PCM / Opus", A.audio.pcm_kbps + " / " + A.audio.opus_kbps + " kbit/s"],
      ["Event JSON (measured)", (bench ? fmt(bench.events.bytes_mean) : ev.bytes_per_event) + " B"], ["Snapshot", ev.snapshot_kb + " kB × " + pct(ev.snapshot_fraction)], ["Heartbeat", ev.heartbeat_bytes + " B / " + ev.heartbeat_period_s + " s"],
      ["Cloud GPU (g5.xlarge)", "$" + co.server_gpu_usd_per_hour + "/h, " + co.server_gpu_streams_capacity + " streams"], ["Event service (m5.large)", "$" + co.server_cpu_usd_per_hour_events + "/h"], ["Storage", "$" + co.storage_usd_per_gb_month + "/GB-month, " + co.retention_days + " d retention"], ["Electricity", "€" + co.energy_eur_per_kwh + "/kWh"]];
    $("assump-table").innerHTML = `<table>${ar.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("")}</table>`;
    $("src-list").innerHTML = Object.entries(A.sources).map(([k, s]) => `<li><a href="${s.url}" target="_blank" rel="noopener">${s.title}</a> <span class="muted">[${k}]</span></li>`).join("");
  })();

  // ------------------------------------------------------------------ live feed
  let liveTimer = null;
  function startLive() {
    if (liveTimer) return;
    const tick = async () => {
      try {
        const [st, evs] = await Promise.all([fetch("/api/stats").then((r) => r.json()), fetch("/api/events?limit=80").then((r) => r.json())]);
        $("live-status").textContent = `connected · server uptime ${fmt(st.uptime_s)} s`;
        const red = st.raw_equiv_bytes && st.bytes_in ? st.raw_equiv_bytes / st.bytes_in : null;
        $("live-heroes").innerHTML = hero(fmt(st.events), "events received", `${st.by_severity.critical || 0} critical · ${st.by_severity.high || 0} high`)
          + hero(fmt(st.by_source.fused || 0), "fused (video+audio) situations", "")
          + hero(fmt(st.bytes_in / 1e3, 1) + " kB", "uplink received", st.raw_equiv_bytes ? `vs ${fmt(st.raw_equiv_bytes / 1e6, 1)} MB raw-stream equivalent` : "")
          + hero(red ? fmt(red) + "×" : "–", "uplink reduction (live)", "");
        $("feed").innerHTML = evs.filter((e) => e.type !== "heartbeat").map((e) => `<div><span>${new Date(e.ts * 1000).toLocaleTimeString()}</span><span class="sev ${e.severity}">${e.severity.toUpperCase()}</span><span>${e.zone}</span><span>${e.source}</span><span>${e.type}${e.degraded ? ' <span class="pill">degraded: ' + e.degraded.join(",") + "</span>" : ""}${e.note ? ' <span class="muted">' + e.note + "</span>" : ""}</span><span>${fmt(e.confidence, 2)}</span></div>`).join("") || '<div class="muted">no events yet</div>';
        const types = Object.entries(st.by_type).filter(([k]) => k !== "heartbeat").sort((a, b) => b[1] - a[1]);
        $("bytype").innerHTML = types.map(([k, v]) => `<span class="pill">${k} <b>${v}</b></span>`).join("");
        const dev = Object.entries(st.devices)[0];
        if (dev) $("node").innerHTML = [["Device", dev[0]], ["Precision", dev[1].precision], ["SoC temp", dev[1].soc_temp_c + " °C"], ["Load level", dev[1].load_level], ["Uplink queue", dev[1].queue], ["p95 tick", dev[1].p95_ms + " ms"]].map(([k, v]) => `<span>${k}</span><b>${v}</b>`).join("");
      } catch (e) {
        $("live-status").textContent = "No server reachable. Open this page via `python -m jetson_sim demo` (http://127.0.0.1:8765/#live).";
      }
    };
    tick(); liveTimer = setInterval(tick, 1000);
  }
  const initial = location.hash.slice(1);
  const ib = initial && document.querySelector(`nav [data-tab="${initial}"]`);
  if (ib) ib.click(); else render();
  window.addEventListener("hashchange", () => { const b = document.querySelector(`nav [data-tab="${location.hash.slice(1)}"]`); if (b) b.click(); });
})();

window.addEventListener("resize", () => { clearTimeout(window.__rz); window.__rz = setTimeout(() => document.querySelector("nav [aria-selected=true]").click(), 150); });
