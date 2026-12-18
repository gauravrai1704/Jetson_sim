# Jetson Quantized Stream Profiler & Bandwidth Sim

**Edge AI for situation analysis.** This repo has three parts:

- a reproducible **FP32 vs INT8 (ONNX/QDQ) multi-stream video + audio pre-analysis benchmark** on synthetic industrial clips
- a **Jetson Orin Nano / NX / AGX sizing calculator**
- a **bandwidth and cost estimator** that compares shipping raw streams to a central AI server with shipping **edge-filtered JSON events**

Everything runs on a laptop with `numpy + onnx + onnxruntime`: no GPU, no PyTorch, no datasets to download.
The same ONNX graphs go unchanged to TensorRT on a Jetson (`scripts/jetson/run_trt.sh`).

### ▶ [Project website and live demo: gauravrai1704.github.io/Jetson_sim](https://gauravrai1704.github.io/Jetson_sim/)

The website runs a **live edge node in your browser**:

- 4 synthetic factory zones (camera + microphone) go through the **real INT8 / FP32 ONNX models from this repo**, using ONNX Runtime Web (WebAssembly) in a Web Worker;
- detections then pass through k-of-n debouncing and video×audio fusion, and only JSON events reach the uplink;
- you can inject incidents, blind a camera or cut the WAN link, and watch the bandwidth reduction and INT8-vs-FP32 latency measured on your own device.

The site also hosts the [sizing & cost calculator](https://gauravrai1704.github.io/Jetson_sim/calculator/), the [report](https://gauravrai1704.github.io/Jetson_sim/report.pdf) and the [slides](https://gauravrai1704.github.io/Jetson_sim/slides.pdf).
`tests/test_site.py` pins the JavaScript port to the Python pipeline: identical model inputs, and the same accuracy on the real models.

![live demo mosaic](docs/demo_mosaic.gif)

## Headline results (measured, `results/latest.json`)

| | FP32 | INT8 (QDQ, per-channel) | Δ |
|---|---|---|---|
| Video accuracy, clean (n=420) | 97.6% | 96.4% | -1.2 pts, 97.4% top-1 agreement |
| Video accuracy, stressed (low light + noise) | 72.1% | 70.2% | -1.9 pts |
| Audio accuracy, clean / 0 dB SNR (n=300) | 100.0% / 97.7% | 99.3% / 97.7% | -0.7 pts |
| Video model size | 835 kB | 232 kB | **3.6× smaller** |
| Inference speed-up (host CPU, p50) | 1× | up to **1.59×** | TensorRT INT8 tensor cores on Orin: run `run_trt.sh` |

Multi-stream run: each configuration runs in a fresh process on a Intel(R) Xeon(R) Processor @ 2.10GHz with 4 threads, 300 ticks at 15 fps.

| Precision | Streams (video+audio) | Motion gate | Frames/s | p50 ms | p95 ms | p99 ms | Audio window ms | Peak RAM MB |
|---|---|---|---|---|---|---|---|---|
| FP32 | 1+1 | off | 520 | 1.05 | 6.15 | 8.24 | 0.64 | 96 |
| INT8 | 1+1 | off | 741 | 0.82 | 4.91 | 6.22 | 0.61 | 96 |
| FP32 | 8+8 | off | 1,000 | 7.42 | 14.46 | 18.29 | 3.17 | 113 |
| INT8 | 8+8 | off | 1,012 | 5.91 | 16.18 | 21.79 | 5.00 | 117 |
| FP32 | 32+32 | off | 1,402 | 19.93 | 35.99 | 43.21 | 9.75 | 175 |
| INT8 | 32+32 | off | 1,513 | 18.70 | 28.63 | 34.76 | 12.91 | 192 |
| INT8 | 32+32 | on | 2,548 | 6.72 | 26.66 | 31.49 | 11.42 | 188 |

Every configuration up to 32+32 streams meets the 66.7 ms real-time budget (15 fps).

**Edge vs raw, default scenario** (8 × 1080p H.265 cameras + 8 mics, 24/7, metered fibre):
raw **25.9 Mbit/s (8,377 GB/month)** → edge events **1.5 kbit/s (0.49 GB/month)**.
That is **16,991× less uplink**. Monthly cost drops from €1,263 to €65, and the Jetson pays for itself in about 6 days.
Over 3 years, TCO is €45,450 → €2,573.

**Live demo** (`python -m jetson_sim demo`): 4 zones over 95 s with scripted incidents and injected failures.
- Fused situations raised: electrical_arc_fault, safety_zone_breach, gas_leak_or_fire, drive_train_failure.
- Fallbacks exercised: camera-blind → audio-only, INT8 drift → FP32, thermal load shedding at levels 1 and 2, WAN outage → store-and-forward.
- Incident recall 100%, event precision 87% (excluding the injected-drift window).
- Uplink: 11.1 kB sent instead of 154 MB of raw streams.

## Quick start

```bash
pip install -r requirements.txt
python -m jetson_sim build          # synth data -> models/*.onnx (FP32 + INT8), ~1 min
python -m jetson_sim bench          # FP32 vs INT8, 1..32 streams -> results/latest.json (~2 min)
python -m jetson_sim demo           # live edge->server demo; open http://127.0.0.1:8765/#live
python -m jetson_sim serve          # calculator UI at http://127.0.0.1:8765/
python -m pytest -q                 # 36 verification tests
```

The models and results are committed, so `demo`, `serve` and `pytest` work straight after cloning.
The calculator also works offline: open `web/index.html` directly in a browser.

CLI calculators:
```bash
python -m jetson_sim size --streams 12 --model yolov8n_640 --precision int8
python -m jetson_sim bandwidth --streams 12 --link cellular_5g --events-per-hour 10
```

## Deliverables map

| Brief | Where |
|---|---|
| Runnable benchmark harness: FPS, latency, RAM, accuracy delta | `jetson_sim/bench.py`, `python -m jetson_sim bench`, `results/` |
| Interactive Jetson sizing + bandwidth/cost calculator, 3 tiers, cited assumptions | `web/index.html` (+ `web/calc.js`), `jetson_sim/calculator.py`, `jetson_sim/assumptions.json` |
| Edge-to-server sensor-fusion architecture diagram | `web/architecture.svg`, `docs/ARCHITECTURE.md` |
| ≥ 10 verification tests | `tests/`: 36 tests, mapped in `docs/VERIFICATION.md` |
| 3–4-page technical report (capability matrix, failure fallbacks) | `report/report.pdf` |
| 5–7 slides | `slides/slides.pdf` |
| 10-minute live demo | `docs/DEMO_SCRIPT.md` |

## Rebuild everything

```bash
make all          # models -> benchmark -> demo -> figures -> web data -> tests
make docs         # report/report.pdf, slides/slides.pdf + slides.pptx (numbers pulled from results/)
make submission   # submission/GIZ2027_Gaurav_Rai_ChV.zip
```

## How it works

```
cameras ─► NVDEC/VIC scale ─► AGC + motion channels ─► motion gate ─┐
                                                                     ├─► INT8 CNNs (batched N streams) ─► fusion ─► JSON events ─► store&forward ─► central server
mics ────► 1 s log-mel (0.5 s hop) ──────────────────────────────────┘        ▲ FP32 shadow check     (k-of-n, rules,      (~314 B/event)
                                                         health & fallback controller (drift, thermal, sensor loss, link loss)
```

- **Synthetic data** (`synth.py`). Procedural conveyor cell with 5 video situations (normal, intrusion, spark, smoke, jam) and 5 audio situations (normal hum, bearing fault, impact, alarm, leak). Every clip is generated from a seed, so the whole pipeline is bit-reproducible.
- **Models** (`models.py`). A Conv/ReLU/Pool CNN trunk with seeded random features and hand-crafted first-layer edge/motion filters, plus a trained softmax head. It is exported as plain ONNX, so the same file runs in ONNX Runtime, TensorRT and on the DLA.
- **INT8 pipeline**. Static post-training quantization (QDQ, per-channel weights) runs a calibration ablation (MinMax / Percentile / Entropy) and keeps the best method. A per-layer sensitivity sweep then keeps only the most sensitive conv layer in FP32 (≈2% of FLOPs). On validation the INT8 gap shrinks from −17.2 pts (naive MinMax) to −5.4 (Percentile) to −0.5 (mixed precision). On the held-out test it is −1.2 pts.
- **Robustness**. Auto-gain normalisation plus degradation-augmented training raised stressed-sensor video accuracy from 20% (chance) to 72%. The before/after is documented in the report.
- **Fusion** (`fusion.py`). k-of-n debouncing per modality, video × audio rule pairing within a 2 s window, noisy-OR confidence, and per-zone cooldown.
- **Fallbacks** (`fallback.py`, `uplink.py`). Precision ladder driven by FP32 shadow agreement, latency/thermal load shedding with hysteresis, camera and mic health checks, and severity-aware store-and-forward.

## Honesty notes
- Host numbers are **measured on a CPU**. Jetson numbers are **modelled projections**: datasheet TOPS × an editable efficiency factor.
  `scripts/jetson/run_trt.sh` + `calibrate_from_trt.py` replace the assumed efficiency with a measured one on real hardware.
- The data is synthetic by design (the brief asks for synthetic or anonymised data). Accuracy figures validate the *pipeline* (quantization deltas, robustness trends, fusion logic). They are not field accuracy.
- Prices and link costs are indicative, every one is sourced in `assumptions.json`, and all of them can be edited in the UI.

---
© 2026 Gaurav Rai, submitted for the GIZ AI Innovation Challenge 2027, Challenge V.
