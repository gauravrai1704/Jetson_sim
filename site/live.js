/* In-browser live edge node: 4 synthetic camera+mic zones -> real INT8/FP32 ONNX models (WebAssembly worker)
 * -> sensor fusion -> JSON events -> simulated uplink. Everything you see is computed live in this tab. */
(function () {
  "use strict";
  const S = window.EdgeSim, $ = (id) => document.getElementById(id);
  const ZONES = ["press-line", "robot-cell", "paint-shop", "conveyor-B"];
  const FPS = 15, ANALYTICS_EVERY = 3; // camera 15 fps, analytics 5 fps per stream
  const RAW_BPS = 3.2e6 / 8 + 32e3 / 8;  // 1080p H.265 + Opus per zone
  const SCENARIOS = {
    arc: { v: 2, a: 2, label: "Spark + impact", hint: "electrical arc fault" },
    breach: { v: 1, a: 3, label: "Intrusion + alarm", hint: "safety zone breach" },
    fire: { v: 3, a: 4, label: "Smoke + gas leak", hint: "gas leak / fire" },
    drive: { v: 4, a: 1, label: "Jam + bearing fault", hint: "drive-train failure" },
  };
  const SCRIPT = [[3, 1, "arc"], [16, 0, "breach"], [29, 2, "fire"], [42, 3, "drive"]]; // [start s, zone, scenario], 9 s each, 56 s loop

  const st = {
    t: 0, tick: 0, prec: "int8", auto: true, wanUp: true, ready: false, busy: false,
    zones: ZONES.map((z, i) => ({ name: z, v: 0, a: 0, until: 0, blind: false, scene: new S.VideoScene(0, 100 + i), hist: null, pred: null, apred: null, alert: 0, degraded: false })),
    lat: { int8: [], fp32: [] }, events: [], queue: [], up: 0, nEvents: 0, nInf: 0, frames: 0,
    fusion: new S.Fusion({ device: "jetson-orin-nano-web", model: { name: "preanalysis-v1", precision: "int8", runtime: "onnxruntime-web" } }),
  };
  let reqId = 0;
  const pending = {};

  // ------------------------------------------------------------------ worker
  const worker = new Worker("infer-worker.js");
  worker.onmessage = (e) => {
    const m = e.data;
    if (m.type === "ready") { st.ready = true; $("lv-status").innerHTML = `<b>●</b> models loaded in ${Math.round(m.ms)} ms · ONNX Runtime Web (WASM SIMD)`; $("lv-status").className = "pill ok"; return; }
    if (m.type === "error") { $("lv-status").textContent = "⚠ " + m.message; $("lv-status").className = "pill bad"; st.busy = false; return; }
    const cb = pending[m.id]; delete pending[m.id];
    if (cb) cb(m);
  };
  function infer(mod, data, n) {
    return new Promise((res) => { const id = ++reqId; pending[id] = res; worker.postMessage({ id, mod, prec: st.prec, data, n }, [data.buffer]); });
  }

  // ------------------------------------------------------------------ canvases
  const tiles = ZONES.map((z, i) => {
    const c = $("cam" + i), ctx = c.getContext("2d");
    return { c, ctx, img: ctx.createImageData(S.W, S.H) };
  });
  function draw(i, frame) {
    const { ctx, img } = tiles[i], d = img.data;
    const z = st.zones[i];
    for (let p = 0, q = 0; p < frame.length; p++, q += 4) { const v = frame[p]; d[q] = v * 0.92; d[q + 1] = v * 0.97; d[q + 2] = v; d[q + 3] = 255; }
    ctx.putImageData(img, 0, 0);
    const alert = z.alert > st.t;
    ctx.strokeStyle = alert ? "#ff4d4f" : "rgba(255,255,255,.15)"; ctx.lineWidth = alert ? 4 : 1; ctx.strokeRect(1, 1, S.W - 2, S.H - 2);
    ctx.fillStyle = "rgba(0,0,0,.55)"; ctx.fillRect(0, 0, S.W, 20); ctx.fillRect(0, S.H - 22, S.W, 22);
    ctx.font = "600 11px ui-monospace, Menlo, monospace"; ctx.fillStyle = "#fff";
    ctx.fillText(`CAM ${i + 1} · ${z.name}`, 6, 14);
    ctx.fillStyle = "#9fb3c8"; ctx.fillText(`t=${st.t.toFixed(1)}s`, S.W - 70, 14);
    if (z.blind) { ctx.fillStyle = "#ffb020"; ctx.font = "700 16px system-ui"; ctx.fillText("CAMERA BLIND → audio-only", 52, 95); }
    const pv = z.pred, pa = z.apred;
    ctx.font = "600 11px ui-monospace, Menlo, monospace";
    if (pv) { ctx.fillStyle = pv.c ? "#ff8f8f" : "#7ee2b8"; ctx.fillText(`▣ ${S.VIDEO_CLASSES[pv.c]} ${(pv.p * 100).toFixed(0)}%`, 6, S.H - 7); }
    if (pa) { ctx.fillStyle = pa.c ? "#ffcf7a" : "#7ee2b8"; ctx.fillText(`♪ ${S.AUDIO_CLASSES[pa.c]} ${(pa.p * 100).toFixed(0)}%`, 165, S.H - 7); }
  }

  // ------------------------------------------------------------------ events / uplink
  const evBytes = (e) => new TextEncoder().encode(JSON.stringify(e)).length * 1.15;
  function emit(evs) {
    for (const e of evs) {
      st.nEvents++; st.events.unshift(e); if (st.events.length > 60) st.events.pop();
      if (st.wanUp) st.up += evBytes(e); else st.queue.push(e);
      if (e.source === "fused" || e.severity === "high" || e.severity === "critical") { const z = st.zones[ZONES.indexOf(e.zone)]; if (z) z.alert = st.t + 3; }
      if (e.source === "fused") flash(e);
    }
    if (evs.length) renderFeed();
  }
  function flash(e) {
    const b = $("lv-banner");
    b.innerHTML = `<b>${e.severity.toUpperCase()}</b> ${e.type.replaceAll("_", " ")} · ${e.zone} · video:${e.modalities.video.class} ${Math.round(e.modalities.video.p * 100)}% + audio:${e.modalities.audio.class} ${Math.round(e.modalities.audio.p * 100)}% → fused ${Math.round(e.confidence * 1000) / 10}%`;
    b.className = "banner show " + e.severity; clearTimeout(flash.t); flash.t = setTimeout(() => (b.className = "banner"), 4500);
  }
  function renderFeed() {
    $("lv-feed").innerHTML = st.events.slice(0, 14).map((e) => `<div class="ev"><span class="sev ${e.severity}">${e.severity}</span><span class="z">${e.zone}</span><span class="src">${e.source}</span><span class="ty">${e.type}${e.degraded ? ' <i>degraded:' + e.degraded.join(",") + "</i>" : ""}${e.note ? ' <i>' + e.note + "</i>" : ""}</span><span class="c">${e.confidence.toFixed(2)}</span></div>`).join("");
    const last = st.events.find((e) => e.source === "fused") || st.events[0];
    if (last) $("lv-json").textContent = JSON.stringify(last, null, 1);
  }
  function health(zone, type, sev, note) {
    emit([{ schema: "1.0", event_id: `jetson-orin-nano-web-h${st.tick}`, ts: +st.t.toFixed(3), device_id: "jetson-orin-nano-web", zone, source: "health", type, severity: sev, confidence: 1, model: {}, note }]);
  }

  // ------------------------------------------------------------------ scenario control
  function setSituation(i, key, dur = 9) {
    const z = st.zones[i], sc = key ? SCENARIOS[key] : null;
    const v = sc ? sc.v : 0, a = sc ? sc.a : 0;
    if (v !== z.v) { z.scene = new S.VideoScene(v, (Math.random() * 1e9) | 0); z.hist = null; }
    z.v = v; z.a = a; z.until = sc ? st.t + dur : 0;
  }
  function autoScript() {
    if (!st.auto) return;
    const lt = st.t % 56;
    for (const [s0, zi, key] of SCRIPT) if (lt >= s0 && lt < s0 + 1 / FPS + 1e-9 && st.zones[zi].v === 0) setSituation(zi, key);
  }

  // ------------------------------------------------------------------ main loop
  async function analytics() {
    if (!st.ready || st.busy) return;
    st.busy = true;
    const idx = st.zones.map((z, i) => i).filter((i) => !st.zones[i].blind && st.zones[i].hist);
    const ts = st.t;
    try {
      if (idx.length) {
        const N = 3 * 96 * 96, buf = new Float32Array(idx.length * N);
        idx.forEach((i, j) => { const h = st.zones[i].hist; S.videoTensor(h[4], h[3], h[0], buf, j * N); });
        const r = await infer("video", buf, idx.length);
        record(r);
        const evs = [];
        idx.forEach((i, j) => {
          const p = Array.from(r.probs.slice(j * 5, j * 5 + 5)); let c = 0; for (let k = 1; k < 5; k++) if (p[k] > p[c]) c = k;
          st.zones[i].pred = { c, p: p[c] };
          evs.push(...st.fusion.ingest(ts, ZONES[i], "video", p));
        });
        emit(evs);
      }
      if (st.tick % 8 < ANALYTICS_EVERY) { // ~2 audio windows / s
        const M = 40 * 32, buf = new Float32Array(4 * M);
        st.zones.forEach((z, i) => S.logmel(S.makeAudio(z.a, (Math.random() * 1e9) | 0), buf, i * M));
        const r = await infer("audio", buf, 4);
        record(r);
        const evs = [];
        st.zones.forEach((z, i) => {
          const p = Array.from(r.probs.slice(i * 5, i * 5 + 5)); let c = 0; for (let k = 1; k < 5; k++) if (p[k] > p[c]) c = k;
          z.apred = { c, p: p[c] };
          evs.push(...st.fusion.ingest(ts, ZONES[i], "audio", p));
        });
        emit(evs);
      }
    } finally { st.busy = false; }
  }
  function record(r) {
    st.nInf += r.n;
    const a = st.lat[r.prec]; a.push({ ms: r.ms, n: r.n, mod: r.mod }); if (a.length > 200) a.shift();
  }

  function step() {
    st.t = st.tick / FPS;
    autoScript();
    st.zones.forEach((z, i) => {
      if (z.until && st.t >= z.until) setSituation(i, null);
      let frame = z.scene.next();
      if (z.blind) frame = frame.map((v) => v * 0.01);
      st.frames++;
      const small = S.downscale(frame);
      if (!z.hist) z.hist = [small, small, small, small, small];
      else { z.hist.shift(); z.hist.push(small); }
      // sensor health: blind camera detection (mean brightness)
      let m = 0; for (let k = 0; k < small.length; k += 7) m += small[k]; m /= small.length / 7;
      const blindNow = m < 0.03;
      if (blindNow !== z.degraded) {
        z.degraded = blindNow; st.fusion.setDegraded(ZONES[i], "video", blindNow);
        if (blindNow) health(ZONES[i], "camera_blind", "high", "video degraded → audio-only analytics"); else { health(ZONES[i], "camera_recovered", "info"); z.hist = null; }
      }
      draw(i, frame);
    });
    if (st.tick % ANALYTICS_EVERY === 0) analytics();
    if (st.tick % (FPS * 10) === 0 && st.tick) { const hb = 160 * 1.15; if (st.wanUp) st.up += hb; }
    st.tick++;
    if (st.tick % 5 === 0) kpis();
  }

  function pctl(a, q) { if (!a.length) return 0; const s = a.slice().sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(q * s.length))]; }
  function kpis() {
    const raw = 4 * RAW_BPS * st.t;
    const fmtB = (b) => b > 1e6 ? (b / 1e6).toFixed(1) + " MB" : (b / 1e3).toFixed(1) + " kB";
    $("k-raw").textContent = fmtB(raw);
    $("k-up").textContent = fmtB(st.up);
    $("k-red").textContent = st.up > 0 ? Math.round(raw / st.up).toLocaleString() + "×" : "–";
    $("k-ev").textContent = st.nEvents;
    $("k-q").textContent = st.queue.length;
    const v = (p) => st.lat[p].filter((x) => x.mod === "video").map((x) => x.ms / x.n);
    const i8 = v("int8"), f32 = v("fp32");
    $("k-i8").textContent = i8.length ? pctl(i8, 0.5).toFixed(1) + " ms" : "–";
    $("k-f32").textContent = f32.length ? pctl(f32, 0.5).toFixed(1) + " ms" : "switch to FP32";
    $("k-sp").textContent = i8.length && f32.length ? (pctl(f32, 0.5) / pctl(i8, 0.5)).toFixed(2) + "×" : "–";
    $("k-inf").textContent = st.nInf.toLocaleString();
    spark();
  }
  function spark() {
    const c = $("lv-spark"), ctx = c.getContext("2d"), W = c.width, H = c.height;
    ctx.clearRect(0, 0, W, H);
    const pts = [...st.lat.int8.map((x) => ({ ...x, p: "int8" })), ...st.lat.fp32.map((x) => ({ ...x, p: "fp32" }))].filter((x) => x.mod === "video");
    const all = [...st.lat.int8, ...st.lat.fp32].filter((x) => x.mod === "video").map((x) => x.ms / x.n);
    const max = Math.max(5, ...all) * 1.15;
    ctx.strokeStyle = "rgba(255,255,255,.08)"; for (let g = 1; g < 4; g++) { ctx.beginPath(); ctx.moveTo(0, H * g / 4); ctx.lineTo(W, H * g / 4); ctx.stroke(); }
    for (const [p, col] of [["fp32", "#4ea1ff"], ["int8", "#ff8a4c"]]) {
      const a = st.lat[p].filter((x) => x.mod === "video").slice(-80);
      if (!a.length) continue;
      ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
      a.forEach((x, k) => { const X = W - (a.length - 1 - k) * (W / 80), Y = H - (x.ms / x.n) / max * H; k ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); });
      ctx.stroke();
    }
    ctx.fillStyle = "#9fb3c8"; ctx.font = "10px system-ui"; ctx.fillText(`${max.toFixed(0)} ms/stream`, 4, 11);
  }

  // ------------------------------------------------------------------ controls
  document.querySelectorAll("[data-prec]").forEach((b) => b.addEventListener("click", () => {
    st.prec = b.dataset.prec; st.fusion.model.precision = st.prec;
    document.querySelectorAll("[data-prec]").forEach((x) => x.setAttribute("aria-pressed", x === b));
  }));
  $("lv-auto").addEventListener("change", (e) => { st.auto = e.target.checked; });
  $("lv-wan").addEventListener("click", () => {
    st.wanUp = !st.wanUp;
    $("lv-wan").textContent = st.wanUp ? "Cut WAN uplink" : "Restore WAN uplink";
    $("lv-wan").classList.toggle("on", !st.wanUp);
    if (st.wanUp) { const n = st.queue.length; for (const e of st.queue) st.up += evBytes(e); st.queue = []; health("node", "uplink_restored", "info", `${n} buffered events replayed in order`); }
    else health("node", "uplink_down", "medium", "store-and-forward buffering");
  });
  ZONES.forEach((z, i) => {
    const sel = $("inj" + i);
    sel.innerHTML = `<option value="">Inject…</option>` + Object.entries(SCENARIOS).map(([k, s]) => `<option value="${k}">${s.label}</option>`).join("") + `<option value="blind">Camera failure (8 s)</option>`;
    sel.addEventListener("change", () => {
      const k = sel.value; sel.value = "";
      if (k === "blind") { st.zones[i].blind = true; setTimeout(() => (st.zones[i].blind = false), 8000); }
      else if (k) setSituation(i, k, 10);
    });
  });

  // start when visible (saves CPU for readers who never scroll)
  let timer = null;
  const io = new IntersectionObserver((ents) => {
    const vis = ents.some((e) => e.isIntersecting);
    if (vis && !timer) timer = setInterval(step, 1000 / FPS);
    else if (!vis && timer) { clearInterval(timer); timer = null; }
  }, { threshold: 0.05 });
  io.observe($("live"));
  window.__edge = st; // for tests / curious judges
})();
