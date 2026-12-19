#!/usr/bin/env python3
"""Generate report/report.html and slides/slides.html from measured results (then: node scripts/render_pdf.js)."""
import base64
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from jetson_sim.calculator import TIERS, bandwidth, load_assumptions, size_all, size_tier  # noqa: E402

A = load_assumptions()
R = json.load(open("results/latest.json"))
D = json.load(open("results/demo_summary.json"))
M = json.load(open("models/models.json"))
acc = R["accuracy"]
runs = {(x["precision"], x["n_video"], x["gating"]): x for x in R["runs"]}
RS = json.load(open("results/real/summary.json"))["rows"] if os.path.exists("results/real/summary.json") else []
R_esc = json.load(open("results/real/esc50.json")) if os.path.exists("results/real/esc50.json") else None
RC = json.load(open("results/real/cctv.json")) if os.path.exists("results/real/cctv.json") else None
RD = json.load(open("results/real/dcase.json")) if os.path.exists("results/real/dcase.json") else None
RG = json.load(open("results/real/dcase_gauss.json")) if os.path.exists("results/real/dcase_gauss.json") else None
BW = bandwidth({}, A)
SZ = size_all({}, A)
BW5G = bandwidth({"data_eur_per_gb": A["costs"]["link_profiles"]["cellular_5g"]["eur_per_gb"]}, A)
BWLAN = bandwidth({"data_eur_per_gb": 0.0}, A)
TL = {k: A["jetson_tiers"][k]["label"].replace("Jetson ", "").replace(" (Super)", "") for k in TIERS}
best_sp = max(v["inference_speedup_p50"] for v in R["int8_vs_fp32"].values())
host = R["meta"]["host"]


def img(path):
    ext = path.rsplit(".", 1)[1]
    mime = {"png": "image/png", "svg": "image/svg+xml", "gif": "image/gif"}[ext]
    return f"data:{mime};base64," + base64.b64encode(open(path, "rb").read()).decode()


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def cap(k, g, prec, **kw):
    return size_tier(k, {"video_gflops": g, "precision": prec, **kw}, A)["max_streams"]


def capability_rows():
    g = M["video"]["gflops"]
    rows = [
        ("Pre-analysis CNN (this repo), INT8 — 1080p15 streams", [cap(k, g, "int8") for k in TIERS]),
        ("YOLOv8n @640, FP32 — streams", [cap(k, 8.7, "fp32") for k in TIERS]),
        ("YOLOv8n @640, INT8 — streams", [cap(k, 8.7, "int8") for k in TIERS]),
        ("YOLOv8s @640, INT8 — streams", [cap(k, 28.6, "int8") for k in TIERS]),
        ("YOLOv8m @640, INT8 — streams", [cap(k, 78.9, "int8") for k in TIERS]),
        ("4K (2160p15) streams, pre-analysis INT8", [cap(k, g, "int8", resolution="2160p") for k in TIERS]),
        ("Binding constraint at INT8 (YOLOv8n, 8 streams)", [size_tier(k, {"video_gflops": 8.7}, A)["bottleneck"] for k in TIERS]),
        ("DLA cores (offload INT8 CNN, free GPU)", [A["jetson_tiers"][k]["dla_cores"] for k in TIERS]),
        ("HW encoder for evidence clips", ["no — JPEG snapshots" if not A["jetson_tiers"][k]["nvenc"] else "yes (NVENC)" for k in TIERS]),
        ("RAM / module power envelope", [f"{A['jetson_tiers'][k]['ram_gb']} GB / {A['jetson_tiers'][k]['power_min_w']}–{A['jetson_tiers'][k]['power_max_w']} W" for k in TIERS]),
        ("Indicative price · $ per YOLOv8n-INT8 stream", [f"${A['jetson_tiers'][k]['price_usd']:,} · ${A['jetson_tiers'][k]['price_usd'] / max(cap(k, 8.7, 'int8'), 1):.0f}" for k in TIERS]),
    ]
    return rows


FALLBACKS = [
    ("INT8 accuracy drift (stale calibration, new camera)", "FP32 shadow inference on 1/3 of batches; agreement &lt; 85–92% over a sliding window",
     "Precision ladder INT8 → FP16 → FP32; health event; recalibration data request", "#25", "t=58–62 s: escalated to FP32 in ≈3 s"),
    ("Engine build/load failure", "exception at session / TensorRT build", "next precision in ladder; FP32 always available", "#25", "–"),
    ("Overload / thermal throttling", "p95 tick latency &gt; budget; SoC temp ≥ 85 / 95 °C", "L1 halve analytics fps; L2 shed lowest-priority streams; hysteretic recovery",
     "#26", "t=81–88 s: L0→L1→L2→L1→L0"),
    ("Camera blind / saturated / frozen", "frame mean &lt; 0.03 or &gt; 0.97; identical frames ≥ 30", "zone becomes audio-only; events flagged degraded, conf × 0.85; health event",
     "#24, #27", "t=40–54 s: bearing fault still reported (audio-only)"),
    ("Microphone dead / clipping", "RMS &lt; 1e-4; &gt; 1% samples at full scale", "zone becomes video-only (symmetric)", "#27", "–"),
    ("WAN / uplink outage", "HTTP send failure", "bounded store-and-forward, in-order replay, severity-aware eviction", "#28, #29, #31", f"t=56–64 s: {D['max_queue']} events buffered, replayed in order"),
    ("Single-frame false positives", "k-of-n debouncing; cross-modal corroboration", "only confirmed, fused, cooled-down situations leave the node", "#21–23", f"{D['event_metrics']['tp']} TP / {D['event_metrics']['fp'] - D['event_metrics']['fp_during_drift']} FP outside drift"),
    ("Scene cut / sensor recovery transients", "label change or recovery event", "motion-history reset (scene-cut guard)", "demo", "no post-recovery ghost alarms"),
]


def dpts(r):
    if r['int8'] is None:
        return "–"
    d = round(100 * (r['int8'] - r['fp32']), 1)
    return f"{d + 0.0:+.1f}" if d else "0.0"


def i8(r, bold=False):
    if r['int8'] is None:
        return "no NN"
    return f"<b>{r['int8']:.3f}</b>" if bold else f"{r['int8']:.3f}"


def beats():
    """Sentence on the published references our edge pipeline beats (from the committed results)."""
    out = []
    if RG:
        out.append(f"on machine sound, a per-machine Gaussian on log-mel statistics (no neural network, {RG['types']['fan']['score_ms_per_clip_after_logmel']:.1f} ms per 10-s clip) "
                   f"reaches AUC <b>{RG['mean_auc_confirm']:.3f}</b> on unseen confirmation clips against <b>{RG['mean_auc_baseline']:.3f}</b> for the official DCASE 2020 baseline, "
                   f"better on {RG['types_beating_baseline_auc_confirm']} of 6 machine types")
    if R_esc and R_esc['int8']['acc'] > R_esc['human_accuracy_reference']:
        out.append(f"on ESC-50, YAMNet at INT8 reaches <b>{pct(R_esc['int8']['acc'])}</b> accuracy, above human listeners ({pct(R_esc['human_accuracy_reference'])}) "
                   f"and the dataset's CNN baseline ({pct(R_esc['piczak_cnn_baseline'])})")
    return "; ".join(out)


def real_section():
    if not RS:
        return ""
    short = lambda r: r['reference_name'].split(';')[0].split(' (')[0]  # noqa: E731
    rows = "".join(f"<tr><td>{r['dataset']}</td><td>{r['metric']}</td><td class='n'>{r['fp32']:.3f}</td><td class='n'>{i8(r)}</td>"
                   f"<td class='n'>{dpts(r)}</td><td>{('%.3f ' % r['reference'] + short(r) + (' ✓' if r.get('beats_reference') else '')) if r['reference'] else '–'}</td></tr>" for r in RS)
    g = RC["motion_gate"]
    return f"""<h2>7. Validation on real public data</h2>
<p>The same recipe was applied to {len({r['dataset'].split(':')[0].split(' (')[0] for r in RS})} real public datasets: a pretrained or compact model, static INT8 QDQ with label-free calibration, batch-1 latency. Data is downloaded on demand, never redistributed (<code>python -m jetson_sim real</code>; licences in <code>docs/DATASETS.md</code>).
On real factory CCTV the motion gate skips <b>{pct(g['skip_rate'], 0)}</b> of frames while {pct(g['recall_moving'], 0)} of frames with motion still reach the CNN (AUROC {g['auroc']:.3f}).
<b>Published baselines beaten</b>: {beats()}. Choices are label-free or made by nested cross-validation; the DCASE result is confirmed on a second, disjoint test sample.
The re-implemented official DCASE autoencoder (a fifth of its training data) is kept as the INT8 study; its reconstruction head stays FP32.</p>
<table><tr><th>Dataset</th><th>Metric</th><th class="n">FP32</th><th class="n">INT8</th><th class="n">Δ pts</th><th>Published reference (✓ = beaten)</th></tr>{rows}</table>"""


def real_slide(foot):
    if not RS:
        return ""
    g = RC["motion_gate"]
    rows = "".join(f"<tr><td><b>{r['dataset']}</b><br><span style='font-size:13px;color:#666'>{r['task']}</span></td><td>{r['metric']}</td>"
                   f"<td class='n'>{r['fp32']:.3f}</td><td class='n' style='white-space:nowrap'>{i8(r, True)}</td><td class='n'>{dpts(r)}</td>"
                   f"<td class='n' style='white-space:nowrap'>{('%.3f' % r['reference'] + (' ✓' if r.get('beats_reference') else '')) if r['reference'] else '–'}</td></tr>" for r in RS)
    q = [r for r in RS if r['int8'] is not None]
    worst = max(100 * (r['fp32'] - r['int8']) for r in q)
    nb = sum(bool(r.get('beats_reference')) for r in RS)
    return f"""<div class="s"><div class="bar"></div><h2>Real public data: {nb} published baselines beaten, INT8 holds</h2>
 <div class="g2" style="grid-template-columns:1.55fr 1fr;gap:26px"><div><table style="font-size:15px"><tr><th>Dataset · task</th><th>Metric</th><th class="n">FP32</th><th class="n">INT8</th><th class="n">Δ pts</th><th class="n">Ref.</th></tr>{rows}</table>
 <p style="font-size:13px;color:#666;margin:8px 0 0">Ref.: official DCASE 2020 baseline (full training set) · PatchCore WRN-50 · human listeners. ✓ = beaten. Data downloaded on demand, never redistributed.</p>
 </div>
 <div><div class="kp" style="grid-template-columns:1fr;margin:0">
 <div class="k"><b>{RG['mean_auc_confirm']:.3f} vs {RG['mean_auc_baseline']:.3f}</b><span>machine-fault AUC on unseen clips: beats the official DCASE baseline on {RG['types_beating_baseline_auc_confirm']}/6 machine types with no neural network ({RG['types']['fan']['score_ms_per_clip_after_logmel']:.1f} ms per clip)</span></div>
 <div class="k"><b>{pct(R_esc['int8']['acc'], 0)} vs {pct(R_esc['human_accuracy_reference'], 0)}</b><span>ESC-50 at INT8 vs human listeners. Plain INT8 broke YAMNet ({pct(R_esc['plain_int8_all_layers']['acc'], 0)}); keeping {len(R_esc['quantization']['fp32_nodes'])} of 28 layers FP32 restored it</span></div>
 <div class="k"><b>{pct(g['skip_rate'], 0)} skipped · ≤ {worst:.1f} pts</b><span>CCTV frames filtered by the motion gate ({pct(g['recall_moving'], 0)} of moving frames still analysed) · largest INT8 loss on any real task</span></div></div></div></div></div>{foot(6)}</div>
"""


def run_row(p, n, g=False):
    x = runs[(p, n, g)]
    return (f"<tr><td>{p.upper()}</td><td>{n}+{n}</td><td>{'on' if g else 'off'}</td><td>{x['video_frames_per_s']:,.0f}</td>"
            f"<td>{x['tick_latency_ms']['p50']:.1f}</td><td>{x['tick_latency_ms']['p95']:.1f}</td><td>{x['tick_latency_ms']['p99']:.1f}</td>"
            f"<td>{x['audio_window_ms']['p50']:.1f}</td><td>{x['rss_peak_mb']:.0f}</td></tr>")


CSS = """
@page { size: A4; margin: 13mm 14mm 12mm; }
body { font-family: 'Inter', 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; font-size: 9.1pt; line-height: 1.38; color: #191919; margin: 0; }
h1 { font-size: 17pt; margin: 0; color: #0e3d7e; letter-spacing: -.2px; }
h2 { font-size: 11.2pt; margin: 10px 0 4px; color: #0e3d7e; border-bottom: 1.5px solid #cce3fd; padding-bottom: 2px; }
h3 { font-size: 9.6pt; margin: 7px 0 2px; }
p { margin: 3px 0 5px; } ul { margin: 2px 0 5px 16px; padding: 0; } li { margin: 1px 0; }
.sub { color: #666; font-size: 9pt; margin: 2px 0 6px; }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin: 6px 0 4px; }
.kpi { border: 1px solid #dfe3e8; border-radius: 8px; padding: 6px 8px; background: #f8fafc; }
.kpi b { display: block; font-size: 14.5pt; color: #0e3d7e; letter-spacing: -.3px; }
.kpi span { font-size: 7.8pt; color: #555; }
table { border-collapse: collapse; width: 100%; font-size: 7.9pt; margin: 3px 0 6px; font-variant-numeric: tabular-nums; }
th, td { border-bottom: 1px solid #e7e7e7; padding: 2.6px 5px; text-align: left; vertical-align: top; }
th { background: #eef5fd; color: #0e3d7e; font-weight: 650; }
td.n, th.n { text-align: right; }
figure { margin: 3px 0 4px; text-align: center; } figcaption { text-align: left; } figure img { width: 100%; } figcaption { font-size: 7.6pt; color: #666; margin-top: 1px; }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; align-items: start; }
.note { background: #eef5fd; border-left: 3px solid #257de0; padding: 4px 8px; font-size: 8.2pt; margin: 4px 0; }
.pb { break-before: page; }
code { font-size: 8pt; background: #f1f3f5; padding: 0 3px; border-radius: 3px; }
.refs { font-size: 6.6pt; color: #444; columns: 3; column-gap: 12px; margin: 0; padding-left: 14px; } .refs li { margin: 0 0 1px; }
"""


def report():
    a = acc
    caps = capability_rows()
    v = M["video"]
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Technical report — Jetson Quantized Stream Profiler & Bandwidth Sim</title><style>{CSS}</style></head><body>
<h1>Jetson Quantized Stream Profiler &amp; Bandwidth Sim</h1>
<div class="sub">Technical report · GIZ AI Innovation Challenge 2027 · Challenge V: Edge AI for Situation Analysis · Gaurav Rai · December 2026 ·
code: github.com/gauravrai1704/Jetson_sim · live demo: gauravrai1704.github.io/Jetson_sim</div>
<div class="kpis">
 <div class="kpi"><b>{pct(a['video']['int8']['clean']['acc'])} / {pct(a['video']['fp32']['clean']['acc'])}</b><span>video accuracy INT8 / FP32: Δ {100 * a['video']['delta_acc_clean']:+.1f} pts, {pct(a['video']['agreement_clean'])} agreement</span></div>
 <div class="kpi"><b>{v['fp32_bytes'] / v['int8_bytes']:.1f}× smaller</b><span>INT8 model ({v['fp32_bytes'] / 1e3:.0f} → {v['int8_bytes'] / 1e3:.0f} kB); up to {best_sp:.2f}× faster on host CPU</span></div>
 <div class="kpi"><b>{BW['reduction_factor']:,.0f}× less uplink</b><span>{BW['raw_mbps']:.1f} Mbit/s raw → {BW['edge_mbps'] * 1000:.1f} kbit/s JSON events (8 cams + 8 mics)</span></div>
 <div class="kpi"><b>{BW['payback_months'] * 30:.0f}-day payback</b><span>€{BW['raw_total_eur_month']:,.0f} → €{BW['edge_total_eur_month']:,.0f}/month; 3-yr TCO −{pct(1 - BW['tco_3y_edge_eur'] / BW['tco_3y_raw_eur'], 0)}</span></div>
</div>
<h2>1. Problem and approach</h2>
<p>An SME robotics/IT integrator needs <b>situation awareness</b> on shop floors: intrusions, sparks, smoke, jams, machine faults and alarms.
Streaming every camera and microphone to a central AI server is expensive. It costs uplink bandwidth (8 × 1080p H.265 ≈ {BW['raw_mbps']:.0f} Mbit/s ≈ {BW['raw_gb_month'] / 1000:.1f} TB/month), GPU hours and storage, and it
fails whenever the WAN fails. The alternative is to run <b>quantized pre-analysis on an NVIDIA Jetson</b> at the edge and send only
<b>fused, debounced JSON events</b>. Taking that decision needs three answers: <i>how much accuracy does INT8 cost?</i>, <i>which Jetson tier is enough?</i> and
<i>what does it save?</i> This project answers all three with one reproducible toolchain: a benchmark harness, a sizing and cost calculator, and a live edge-to-server prototype.</p>
<figure><img src="{img('web/architecture.svg')}" style="width:90%;display:block;margin:auto"><figcaption>Fig. 1. Edge-to-server sensor-fusion architecture. Bottom: the raw-stream baseline that the edge node replaces.</figcaption></figure>
<h2>2. Benchmark harness (deliverable 1)</h2>
<p><b>Data.</b> A procedural generator renders a 320×180 conveyor-cell camera (belt texture, boxes, exposure drift, shake, noise) with five situations
(normal, intrusion, spark, smoke, jam). It also renders a 16 kHz motor microphone with five situations (hum, bearing fault, impact, alarm, leak).
Every clip derives from a seed, so the results are bit-reproducible and contain no personal data. Test sets use held-out seeds; the stressed variants add low light (×0.45 gain) plus σ=12 noise, or factory noise at 0 dB SNR.</p>
<p><b>Models.</b> The video network has a 5-layer Conv/ReLU trunk (0.13 GFLOP at 96×96, 3 channels: AGC-normalised frame + two motion-difference maps). The audio network has a 3-layer CNN on a 40×32 log-mel (6 MFLOP).
Both trunks are seeded random-feature CNNs with hand-crafted first-layer edge/Laplacian filters. Only the softmax head is trained (numpy), and the result is exported as plain ONNX that ONNX Runtime, TensorRT and the DLA all accept.
<b>INT8 pipeline.</b> Static post-training quantization (QDQ, per-channel symmetric weights, asymmetric activations) runs a calibration ablation and keeps the best method.
A per-layer sensitivity sweep then keeps only the most sensitive layer in FP32. On validation, the agreement with FP32 went MinMax {pct(v['calibration_ablation']['minmax']['agreement'])} →
Percentile {pct(v['calibration_ablation']['percentile']['agreement'])} → mixed precision with <code>conv0</code> in FP32 (≈2% of FLOPs): {pct(v['layer_sensitivity']['conv0']['agreement_if_fp32'])}.</p>
<p><b>Measurement.</b> Each (precision, N streams) configuration runs in a <i>fresh process</i>. It replays N cameras at 15 fps and N microphones (1 s windows) through the full path:
frame copy, area-downscale, motion channels, batched inference and log-mel. It records aggregate FPS, p50/p95/p99 tick latency, audio-window latency and peak RSS (sampled at 5 ms).
Host: {host['cpu']}, {host['threads']} threads, ONNX Runtime {host['onnxruntime']} (CPU EP), {R['meta']['ticks']} ticks per configuration.</p>
<div class="two">
<div><table><tr><th>Prec.</th><th>Streams</th><th>Gate</th><th class="n">fps</th><th class="n">p50</th><th class="n">p95</th><th class="n">p99 ms</th><th class="n">audio</th><th class="n">RAM MB</th></tr>
{''.join(run_row(p, n) for n in (1, 8, 32) for p in ('fp32', 'int8'))}{run_row('int8', 32, True)}</table>
<p style="font-size:8pt">All configurations up to 32+32 streams meet the 66.7 ms real-time budget. Motion-change gating skips {pct(runs[('int8', 32, True)]['gated_fraction'], 0)} of inferences.
The CPU INT8 speed-up is modest ({best_sp:.2f}× at best) because this host has no VNNI/AMX, and the INT8 RSS is slightly <i>higher</i> because of QDQ runtime buffers. Both are reported as measured.</p></div>
<figure><img src="{img('docs/figures/accuracy.png')}"><figcaption>Fig. 2. Accuracy on held-out seeds (video n={a['video']['n_samples']}, audio n={a['audio']['n_samples']}).</figcaption></figure>
</div>
<figure><img src="{img('docs/figures/throughput_latency.png')}" style="width:56%"><figcaption>Fig. 3. Aggregate throughput and per-tick latency against concurrent streams (FP32 and INT8).</figcaption></figure>
<p><b>Robustness finding.</b> The first model scored 91% clean but only <b>20%</b> (chance) on stressed video. Adding automatic-gain normalisation, a 3×3 area pre-filter and
degradation-augmented training raised stressed accuracy to <b>{pct(a['video']['fp32']['stressed']['acc'], 0)}</b> (FP32) and {pct(a['video']['int8']['stressed']['acc'], 0)} (INT8) while clean accuracy rose to {pct(a['video']['fp32']['clean']['acc'])}.
Low light remains the dominant risk, which is why the fallback layer monitors it (Section 5).</p>

<h2>3. Jetson sizing model (deliverable 2)</h2>
<p>For each tier the calculator computes three utilisations. <b>Compute</b> = streams × analytics-fps × GFLOP ÷ (dense peak × realised efficiency).
Datasheet TOPS are INT8 <i>sparse</i>, so dense = ½ and FP16 = ¼; FP32 uses CUDA cores only (cores × 2 × clock); efficiency defaults are 0.30 / 0.35 / 0.45.
<b>Memory</b> = JetPack baseline 1.6 GB + CUDA/TRT context 0.5 GB + NV12 decode pools (12 surfaces per stream) + weights + activations. <b>Decode</b> = pixel rate ÷ NVDEC capacity (1080p30 equivalents).
A tier <i>fits</i> when all three are ≤ 75% headroom. The recommendation is the cheapest tier that fits, scaling out when none does. Every constant lives in <code>assumptions.json</code> with a source.
The same file drives the Python CLI and the web UI; a parity test checks they agree. <code>scripts/jetson/run_trt.sh</code> + <code>calibrate_from_trt.py</code> replace the assumed efficiency with a measured one on real hardware.</p>
<figure><img src="{img('docs/figures/jetson_capacity.png')}" style="width:54%"><figcaption>Fig. 4. 1080p15 streams sustainable at ≤75% utilisation. At FP32 the GPU is the bottleneck; at INT8 it moves to NVDEC decode, so <b>INT8 turns a compute problem into an I/O problem</b>.</figcaption></figure>

<h2>4. Bandwidth and cost estimator (deliverable 2)</h2>
<p><b>Raw path</b>: Σ stream bitrates (1080p H.265 3.2 Mbit/s, Opus 32 kbit/s) → data cost, plus cloud GPUs at 16 streams per g5.xlarge ($1.006/h), plus 30-day storage. <b>Edge path</b>:
events/h × measured JSON size ({R['events']['bytes_mean']:.0f} B) × 1.15 framing, plus 20% of events with a 60 kB snapshot, plus 10 s heartbeats. It pays one CPU event service, Jetson energy at €0.20/kWh, and Jetson capex.
In the default scenario (8 cams + 8 mics, 6 events/h/stream, metered fibre at €0.05/GB) uplink falls by <b>{BW['reduction_factor']:,.0f}×</b>, monthly cost goes from €{BW['raw_total_eur_month']:,.0f} to €{BW['edge_total_eur_month']:,.0f}, and payback is {BW['payback_months'] * 30:.0f} days.
<b>Sensitivity.</b> On a 5G IoT plan (€1.50/GB) raw costs €{BW5G['raw_total_eur_month']:,.0f}/month. On a free on-prem LAN the saving is still €{BWLAN['saving_eur_month']:,.0f}/month, from the GPU and storage avoided.
At 120 events/h/stream the edge uplink is still under 0.1 Mbit/s. The estimator reports <i>no payback</i> rather than a fake one when edge saves nothing (test #18).</p>
<figure><img src="{img('docs/figures/cost.png')}" style="width:52%"><figcaption>Fig. 5. Monthly cost components and 36-month cumulative cost (default scenario).</figcaption></figure>

<h2>5. Capability matrix</h2>
<table><tr><th>Capability (1080p15 unless stated; ≤75% utilisation)</th>{''.join(f'<th>{TL[k]}</th>' for k in TIERS)}</tr>
{''.join(f'<tr><td>{n}</td>' + ''.join(f'<td>{x}</td>' for x in vals) + '</tr>' for n, vals in caps)}
</table>
<p><b>Guidance.</b> Orin Nano 8GB suits up to about 16 cameras of lightweight pre-analysis, or YOLOv8n-class detection in INT8, and has the lowest $/stream. It has no NVENC, so evidence is sent as JPEG snapshots.
Orin NX 16GB adds DLA offload and NVENC evidence clips, and handles YOLOv8s INT8 at about 27 streams. AGX Orin is for 4K, larger detectors (YOLOv8m), or consolidating more than 30 streams per box.</p>

<h2>6. Failure modes and fallbacks</h2>
<table><tr><th>Failure</th><th>Detection</th><th>Fallback</th><th>Test</th><th>Live-demo evidence</th></tr>
{''.join(f'<tr><td>{a_}</td><td>{b_}</td><td>{c_}</td><td>{d_}</td><td>{e_}</td></tr>' for a_, b_, c_, d_, e_ in FALLBACKS)}
</table>
<figure><img src="{img('docs/figures/demo_timeline.png')}" style="width:58%"><figcaption>Fig. 6. Live demo (95 s, 4 zones): injected failures and controller response. Incident recall {pct(D['event_metrics']['incident_recall'], 0)}; event precision {pct(D['event_metrics']['precision_excl_injected_drift'], 0)} outside the injected-drift window ({D['event_metrics']['fp_during_drift']} false alarms leaked during drift before the shadow check escalated). {D['uplink_bytes'] / 1e3:.1f} kB sent instead of {D['raw_equivalent_bytes'] / 1e6:.0f} MB raw.</figcaption></figure>

{real_section()}
<h2>8. Verification, limitations and next steps</h2>
<p><b>Verification (deliverable 3).</b> 48 automated tests (<code>pytest</code>, ≈20 s, incl. Python↔browser parity and real-data guards) cover reproducibility, the INT8 accuracy budget (Δ ≤ 3 pts, agreement ≥ 93% on unseen seeds), harness metrics, hand-checked bandwidth maths,
sizing monotonicity, Python↔JS parity, the sourcing of every assumption, fusion rules, all fallback policies, store-and-forward ordering and eviction, an HTTP round-trip with an outage, an end-to-end demo and headless UI rendering (<code>docs/VERIFICATION.md</code>).</p>
<p><b>Limitations.</b> (1) The Jetson figures are <i>modelled</i>; host figures are measured on a CPU. (2) The core benchmark is synthetic. Section 7 checks the INT8 recipe on real public data, but not on the customer's own site.
(3) The random-feature trunk trades accuracy for a dependency-free toolchain; a production deployment would fine-tune a detector (e.g. YOLOv8n) on site data.
<b>Next steps.</b> Run <code>run_trt.sh</code> on Orin Nano and NX to calibrate efficiency; fine-tune on anonymised site recordings; add DLA placement and DeepStream batching; add an MQTT transport.</p>
<p style="font-size:7.6pt;margin:4px 0 1px"><b>Sources</b> (full URLs in <code>jetson_sim/assumptions.json</code>):</p>
<ol class="refs">{''.join(f"<li>{s['title']} ({s['url'].split('/')[2]})</li>" for s in A['sources'].values())}</ol>
</body></html>"""


SCSS = """
@page { size: 1280px 720px; margin: 0; }
* { box-sizing: border-box; }
body { margin: 0; font-family: 'Inter', 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; color: #191919; }
.s { width: 1280px; height: 720px; padding: 46px 58px 40px; position: relative; overflow: hidden; break-after: page; background: #fff; }
.s h1 { font-size: 38px; margin: 0 0 8px; color: #0e3d7e; letter-spacing: -.5px; }
.s h2 { font-size: 30px; margin: 0 0 18px; color: #0e3d7e; letter-spacing: -.3px; }
.s .lead { font-size: 18px; color: #444; margin: 0 0 18px; max-width: 1060px; }
.s ul { font-size: 18px; line-height: 1.5; margin: 0; padding-left: 22px; } .s li { margin-bottom: 6px; }
.foot { position: absolute; bottom: 16px; left: 58px; right: 58px; font-size: 12px; color: #888; display: flex; justify-content: space-between; }
.bar { position: absolute; top: 0; left: 0; right: 0; height: 8px; background: linear-gradient(90deg, #0e3d7e, #257de0, #00b894); }
.kp { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin: 18px 0; }
.k { border: 1px solid #dfe3e8; border-radius: 14px; padding: 14px 16px; background: #f8fafc; }
.k b { display: block; font-size: 34px; color: #0e3d7e; letter-spacing: -.8px; } .k span { font-size: 14px; color: #555; }
.g2 { display: grid; grid-template-columns: 1fr 1fr; gap: 26px; align-items: start; }
.g2b { display: grid; grid-template-columns: 1.25fr 1fr; gap: 26px; align-items: start; }
img { max-width: 100%; }
table { border-collapse: collapse; width: 100%; font-size: 14px; } th, td { padding: 6px 8px; border-bottom: 1px solid #e7e7e7; text-align: left; }
th { background: #eef5fd; color: #0e3d7e; }
.title { background: linear-gradient(130deg, #0e3d7e, #1b64be 55%, #257de0); color: #fff; }
.title h1 { color: #fff; font-size: 46px; margin-top: 22px; } .title .lead { color: #dbe9fb; font-size: 22px; }
.title .k { background: rgba(255,255,255,.1); border-color: rgba(255,255,255,.25); } .title .k b { color: #fff; } .title .k span { color: #dbe9fb; }
.tag { display: inline-block; background: #eef5fd; color: #0e3d7e; border-radius: 20px; padding: 4px 12px; font-size: 14px; font-weight: 600; margin: 0 6px 6px 0; }
"""


def slides():
    a = acc
    v = M["video"]
    foot = lambda n: f'<div class="foot"><span>Gaurav Rai · GIZ AI Innovation Challenge 2027 · Ch V</span><span>{n} / {7 if RS else 6}</span></div>'  # noqa: E731
    caps = capability_rows()
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Slides — Jetson Quantized Stream Profiler</title><style>{SCSS}</style></head><body>
<div class="s title">
 <div style="font-size:16px;letter-spacing:2px;opacity:.8">GIZ AI INNOVATION CHALLENGE 2027 · CHALLENGE V · EDGE AI FOR SITUATION ANALYSIS</div>
 <h1>Jetson Quantized Stream Profiler<br>&amp; Bandwidth Sim</h1>
 <p class="lead">Ship <b>what happened</b>, not what the camera saw. A measured FP32→INT8 edge pipeline, Jetson Orin sizing and the economics of edge-filtered events.</p>
 <div class="kp">
  <div class="k"><b>{100 * a['video']['delta_acc_clean']:+.1f} pts</b><span>INT8 accuracy cost ({pct(a['video']['agreement_clean'])} agreement)</span></div>
  <div class="k"><b>{BW['reduction_factor']:,.0f}×</b><span>less uplink than raw streams</span></div>
  <div class="k"><b>{BW['payback_months'] * 30:.0f} days</b><span>Jetson payback (default scenario)</span></div>
  <div class="k"><b>48 / 48</b><span>verification tests passing</span></div>
 </div>
 <div style="display:flex;gap:26px;align-items:flex-end;margin-top:8px"><img src="{img('docs/figures/mosaic_still.png')}" style="width:520px;border-radius:10px;border:2px solid rgba(255,255,255,.35)">
 <div style="font-size:17px;color:#dbe9fb;line-height:1.6">Live prototype: 4 synthetic camera+mic zones<br>→ INT8 pre-analysis on the edge<br>→ fused JSON situations to a central server<br><br><b style="color:#fff;font-size:19px">Gaurav Rai</b><br>github.com/gauravrai1704/Jetson_sim<br>▶ gauravrai1704.github.io/Jetson_sim</div></div>
</div>
<div class="s"><div class="bar"></div><h2>Problem → architecture: put the filter where the sensor is</h2>
 <div class="g2b"><img src="{img('web/architecture.svg')}">
 <ul><li>8 cameras + 8 mics streamed raw = <b>{BW['raw_mbps']:.0f} Mbit/s</b>, {BW['raw_gb_month'] / 1000:.1f} TB/month, a cloud GPU, and blind whenever the WAN drops</li>
 <li>Edge node: HW decode → AGC + motion channels → <b>batched INT8 CNNs</b> → <b>video × audio fusion</b> → ~{R['events']['bytes_mean']:.0f} B JSON events</li>
 <li>Health controller: precision ladder, thermal load shedding, sensor-loss fallbacks, store-and-forward</li>
 <li>Server: correlation, escalation, heavy verification <b>only on demand</b></li></ul></div>{foot(2)}</div>
<div class="s"><div class="bar"></div><h2>Benchmark: FP32 vs INT8, 1 → 32 concurrent video + audio streams</h2>
 <div class="g2" style="grid-template-columns:1.15fr 1fr"><div><img src="{img('docs/figures/throughput_latency.png')}">
 <ul style="font-size:16px;margin-top:8px"><li>Fresh process per configuration: FPS, p50/p95/p99, audio windows, peak RAM</li><li>All configurations up to <b>32+32 streams</b> stay within the 15 fps budget on a 4-thread CPU</li><li>Synthetic, seed-reproducible industrial clips: 5 video + 5 audio situations</li></ul></div>
 <div><table><tr><th></th><th>FP32</th><th>INT8</th></tr>
 <tr><td>Video acc. (clean)</td><td>{pct(a['video']['fp32']['clean']['acc'])}</td><td>{pct(a['video']['int8']['clean']['acc'])}</td></tr>
 <tr><td>Video acc. (low light + noise)</td><td>{pct(a['video']['fp32']['stressed']['acc'])}</td><td>{pct(a['video']['int8']['stressed']['acc'])}</td></tr>
 <tr><td>Audio acc. (clean / 0 dB)</td><td>{pct(a['audio']['fp32']['clean']['acc'])} / {pct(a['audio']['fp32']['stressed']['acc'])}</td><td>{pct(a['audio']['int8']['clean']['acc'])} / {pct(a['audio']['int8']['stressed']['acc'])}</td></tr>
 <tr><td>Video model</td><td>{v['fp32_bytes'] / 1e3:.0f} kB</td><td>{v['int8_bytes'] / 1e3:.0f} kB</td></tr></table>
 <p style="font-size:16px;margin-top:14px"><b>Quantization engineering, measured</b></p>
 <span class="tag">MinMax {pct(v['calibration_ablation']['minmax']['agreement'], 0)} agree</span><span class="tag">Percentile {pct(v['calibration_ablation']['percentile']['agreement'], 0)}</span><span class="tag">+ conv0 in FP32 → {pct(v['layer_sensitivity']['conv0']['agreement_if_fp32'], 0)}</span>
 <p style="font-size:16px"><b>Robustness:</b> stressed video 20% → {pct(a['video']['fp32']['stressed']['acc'], 0)} via AGC + area pre-filter + degradation-augmented training.</p>
 <p style="font-size:14px;color:#666">QDQ ONNX → TensorRT explicit INT8 unchanged (<code>run_trt.sh</code>).</p>
 <img src="{img('docs/figures/accuracy.png')}" style="width:78%"></div></div>{foot(3)}</div>
<div class="s"><div class="bar"></div><h2>Jetson sizing: INT8 turns a compute problem into an I/O problem</h2>
 <div class="g2" style="grid-template-columns:1.35fr 1fr"><div><img src="{img('docs/figures/jetson_capacity.png')}">
 <div class="kp" style="grid-template-columns:repeat(3,1fr);margin-top:14px">
 <div class="k"><b>5 → 16</b><span>Orin Nano YOLOv8n streams, FP32 → INT8</span></div>
 <div class="k"><b>NVDEC</b><span>becomes the binding limit at INT8, not the GPU</span></div>
 <div class="k"><b>$16</b><span>per stream on Orin Nano: the cheapest tier that fits wins</span></div></div></div>
 <table><tr><th>1080p15, ≤75% util.</th>{''.join(f'<th>{TL[k].replace(" 8GB", "").replace(" 16GB", "").replace(" 64GB", "")}</th>' for k in TIERS)}</tr>
 {''.join(f'<tr><td>{n.split(" — ")[0].replace(" (this repo)", "").replace("Pre-analysis CNN", "Pre-analysis")}</td>' + ''.join(f'<td>{x}</td>' for x in vals) + '</tr>' for n, vals in [caps[i] for i in (0, 1, 2, 3, 4, 7, 10)])}
 </table></div>
 <p class="lead" style="margin-top:8px;font-size:16px">Compute, memory and NVDEC are each modelled from cited datasheet figures with an editable efficiency. One <code>assumptions.json</code> drives the CLI and the web UI (parity-tested). The cheapest tier that fits is recommended.</p>{foot(4)}</div>
<div class="s"><div class="bar"></div><h2>Bandwidth &amp; cost: raw streams vs edge-filtered events</h2>
 <div class="kp"><div class="k"><b>{BW['raw_mbps']:.1f} → {BW['edge_mbps'] * 1000:.1f}</b><span>Mbit/s raw → kbit/s events</span></div>
 <div class="k"><b>€{BW['raw_total_eur_month']:,.0f} → €{BW['edge_total_eur_month']:,.0f}</b><span>per month (fibre, €0.05/GB)</span></div>
 <div class="k"><b>€{BW5G['raw_total_eur_month']:,.0f}</b><span>raw/month on 5G IoT (€1.50/GB)</span></div>
 <div class="k"><b>−{pct(1 - BW['tco_3y_edge_eur'] / BW['tco_3y_raw_eur'], 0)}</b><span>3-year TCO incl. Jetson + energy</span></div></div>
 <img src="{img('docs/figures/cost.png')}" style="width:86%;display:block;margin:0 auto">{foot(5)}</div>
{real_slide(foot)}<div class="s"><div class="bar"></div><h2>Reliability: every failure has a detector, a fallback and a test</h2>
 <div class="g2" style="grid-template-columns:1fr 1.1fr"><div><table><tr><th>Failure</th><th>Fallback</th></tr>
 <tr><td>INT8 drift</td><td>FP32 shadow check → INT8→FP16→FP32</td></tr><tr><td>Thermal / overload</td><td>halve fps → shed low-priority streams</td></tr>
 <tr><td>Camera blind / frozen</td><td>audio-only, flagged <i>degraded</i></td></tr><tr><td>Mic dead / clipping</td><td>video-only</td></tr>
 <tr><td>WAN outage</td><td>store-and-forward, critical never evicted</td></tr><tr><td>Flicker / false alarms</td><td>k-of-n, cross-modal fusion, cooldown</td></tr></table>
 </div><div><div class="kp" style="grid-template-columns:repeat(2,1fr);margin:0 0 12px">
 <div class="k"><b>{round(D['event_metrics']['incident_recall'] * D['event_metrics']['incidents'])} / {D['event_metrics']['incidents']}</b><span>incidents detected: {len(D['fused_situations'])} fused + 1 audio-only while camera blind</span></div>
 <div class="k"><b>{pct(D['event_metrics']['precision_excl_injected_drift'], 0)}</b><span>event precision outside the injected INT8-drift window</span></div>
 <div class="k"><b>{D['reduction_factor']:,.0f}×</b><span>less uplink in the live run ({D['uplink_bytes'] / 1e3:.0f} kB vs {D['raw_equivalent_bytes'] / 1e6:.0f} MB)</span></div>
 <div class="k"><b>48 tests</b><span>green in ≈20 s · <code>pytest -q</code></span></div></div>
 <p style="font-size:16px;margin:0"><b>Next:</b> calibrate on a real Orin with <code>run_trt.sh</code> → site data → MQTT + DeepStream.</p></div></div>
 <img src="{img('docs/figures/demo_timeline.png')}" style="width:60%;display:block;margin:8px auto 0">{foot(7 if RS else 6)}</div>
</body></html>"""


os.makedirs("report", exist_ok=True)
os.makedirs("slides", exist_ok=True)
open("report/report.html", "w").write(report())
open("slides/slides.html", "w").write(slides())
print("report/report.html, slides/slides.html written")
