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

## Real public data (`python -m jetson_sim real`)

The synthetic benchmark proves the pipeline. The **real-data track** checks the same edge recipe on **5 real public datasets**.
The recipe is a pretrained or compact model, static INT8 QDQ, and a calibration and mixed-precision choice made **without test labels**.
The datasets are downloaded on demand into `data/` and never redistributed. Sources, licences and citations are in [`docs/DATASETS.md`](docs/DATASETS.md); results are in `results/real/`.

**Two published baselines beaten, with edge-sized compute:**

- **Machine faults from sound (MIMII + ToyADMOS, DCASE 2020 Task 2).** Mean AUC is **0.821** against **0.735** for the official baseline, and higher on **all 6 machine types**. pAUC is 0.655 vs 0.597.
  - The method uses no neural network: per machine ID, a Gaussian over clip-level log-mel statistics. It scores a 10-s clip in ≈0.5 ms after the log-mel.
  - No anomaly labels are used, and nothing is tuned per machine type.
  - The numbers come from a **second, disjoint test sample** that was never used for any design choice. On the development sample the result is 0.834.
  - Per type (ours vs official): fan 0.704 vs 0.658 · pump 0.801 vs 0.729 · slider 0.883 vs 0.848 · valve 0.917 vs 0.663 · ToyCar 0.868 vs 0.788 · ToyConveyor 0.752 vs 0.725.
- **Environmental sound events (ESC-50).** YAMNet at **INT8** reaches **85.2%** accuracy, above **human listeners (81.3%)** and the dataset's CNN baseline (64.5%).
  - Most clips are padded with digital silence. Dropping those patches and classifying patch embeddings lifted accuracy from 68% to 86%.
  - The silence threshold is chosen by nested cross-validation, never on the test fold.

![real data](docs/figures/real_data.png)

| Dataset (real) | Task | Metric | FP32 | INT8 | Δ | Reference |
|---|---|---|---|---|---|---|
| **MIMII + ToyADMOS** (DCASE 2020 T2), 6 machine types | machine faults: per-machine Gaussian, no NN (unseen confirmation clips) | mean AUC | **0.821** | no NN | – | 0.735 official baseline ✓ beaten |
| ″ | machine faults: official autoencoder re-implemented (INT8 study, 1/5 of the training data) | mean AUC | 0.703 | 0.702 | −0.1 | 0.735 official baseline |
| **MVTec AD** (MVTec, Munich), 8 categories | unsupervised visual defect detection | image AUROC | 0.961 | 0.948 | −1.3 | 0.991 PatchCore WRN-50 (6× the parameters) |
| **D-Fire**, 4,306 official test images | fire / smoke alarm | AUROC | 0.909 | 0.907 | −0.2 | fire alone: 0.964 / 0.963 |
| **Industrial static cameras**, 5 factory cameras | person in zone, leave-one-camera-out | AUROC | 0.983 | 0.983 | 0.0 | 31 of 33 person episodes caught |
| **ESC-50**, 2,000 clips | 50-class sound events (YAMNet probe, 5-fold CV) | accuracy | **0.859** | **0.852** | −0.7 | 0.813 human listeners ✓ beaten |

What the real data showed. These are findings, not just scores:

- **The motion gate holds on real footage.** On real factory CCTV it skips **43%** of frames, and **94%** of frames with a moving person or wheelbarrow still reach the CNN (AUROC 0.988, leave-one-camera-out).
- **Plain INT8 can collapse, and the label-free rule catches it.** Under plain INT8, YAMNet (a MobileNet-v1 depthwise net) fell to 0.57 cosine similarity with FP32, and ESC-50 accuracy fell to **2.6%**, chance level.
  - The cause is three deep layers with 20–120× channel-range imbalance.
  - The same per-layer sensitivity rule that kept `conv0` in FP32 in the synthetic model kept 8 of 28 layers (33% of FLOPs) in FP32. That brought INT8 to **85.2%**, within 0.7 pts of FP32.
- **ResNet-18 INT8 runs about 2× faster on CPU** (D-Fire: 6.3 → 3.1 ms per frame, MVTec: 4.3 → 2.3 ms) and is 4× smaller (11.1 → 2.8 MB).
- **Where INT8 still costs:** small-detail inspection (MVTec *screw*: 0.899 → 0.823). That category is the one to ship in FP16 through the precision ladder.
  - MVTec is the one published reference we do not beat. PatchCore uses a WideResNet-50 (69 M parameters) against our ResNet-18 (11.7 M).
  - Using all training images instead of 200 did not help (cable +0.7 pts, capsule −1.4 pts).
- **Three bugs found and fixed through real data, all kept as regression tests.**
  - An 8-unit ReLU bottleneck in the DCASE autoencoder died during training; it is now linear.
  - Border patches of periodic textures dominated PatchCore's score (grid AUROC 0.50). Per-position normalisation, learned from held-out *normal* images only, raised it to 0.91.
  - Our DCASE pAUC was not on the official scale. It now equals scikit-learn's `roc_auc_score(max_fpr=0.1)` exactly, which is what the official baseline calls.

## Quick start

```bash
pip install -r requirements.txt
python -m jetson_sim build          # synth data -> models/*.onnx (FP32 + INT8), ~1 min
python -m jetson_sim bench          # FP32 vs INT8, 1..32 streams -> results/latest.json (~2 min)
python -m jetson_sim demo           # live edge->server demo; open http://127.0.0.1:8765/#live
python -m jetson_sim serve          # calculator UI at http://127.0.0.1:8765/
python -m pytest -q                 # 48 verification tests
```

The models and results are committed, so `demo`, `serve` and `pytest` work straight after cloning. `make real` re-runs the real-data track (about 4 GB of downloads, about 1 h on 4 CPU cores).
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
| Edge-to-server sensor-fusion architecture diagram | `overleaf/architecture.pdf` (diagram, walkthrough, design choices, tests), `web/architecture.svg`, `docs/ARCHITECTURE.md` |
| ≥ 10 verification tests | `tests/`: 48 tests, mapped in `docs/VERIFICATION.md` |
| 3–4-page technical report (capability matrix, failure fallbacks) | `overleaf/report.pdf` (LaTeX source alongside) |
| 5–7 slides | `overleaf/slides.pdf`, `overleaf/slides.pptx` |
| 10-minute live demo | `docs/DEMO_SCRIPT.md` |
| In-depth technical handbook (concepts, design, results, Q&A), LaTeX | [`docs/handbook/handbook.pdf`](docs/handbook/handbook.pdf) |
| Report and slides as LaTeX (Overleaf-ready), plus `.pptx` with speaker notes | [`overleaf/`](overleaf/) |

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
- The core benchmark is synthetic by design (the brief asks for synthetic or anonymised data). The real-data track adds evidence on public recordings, but it is still not the customer's own site. The DCASE subset uses about a fifth of the official training clips, and real-data latencies are batch-1 on a shared 4-core CPU.
- "Beaten" means the **official baseline** and **human listeners**, not the state of the art.
  - Top DCASE 2020 Task 2 systems reach higher AUC with large neural ensembles.
  - AudioSet-pretrained transformers exceed 95% on ESC-50.
  - The point is that edge-sized compute (no neural network for machine sound; a 3.7 M-parameter MobileNet at INT8 for audio events) clears the published bar.
- Our DCASE detectors train on about a fifth of the training clips the official baseline used.
- Prices and link costs are indicative, every one is sourced in `assumptions.json`, and all of them can be edited in the UI.

---
© 2026 Gaurav Rai, submitted for the GIZ AI Innovation Challenge 2027, Challenge V.
