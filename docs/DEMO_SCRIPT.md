# 10-minute live demo: run sheet

**Before the call.** Run `pip install -r requirements.txt` and `python -m pytest -q` (all green). Open two terminals and one browser tab.
Use a font size readable on a shared screen.
**Zero-install backup:** if the laptop or terminal fails, open <https://gauravrai1704.github.io/Jetson_sim/#live>. The same INT8/FP32 models run in the browser, and you can inject incidents, blind a camera, cut the WAN link and toggle INT8/FP32 live.

| Time | What to show | Command / click | Talking point |
|---|---|---|---|
| 0:00–1:00 | Problem + architecture | Browser → `web/index.html` → *Overview* | "Ship what happened, not what the camera saw." Walk the diagram left → right. |
| 1:00–3:00 | Benchmark harness | Terminal: `python -m jetson_sim bench --quick` (≈15 s), then the *Benchmark results* tab (full run) | FP32 vs INT8: −1.2 pts, 97% agreement, 3.6× smaller. Each config runs in a fresh process, so RAM is clean. Stressed sensors: robustness story (20% → 72%). |
| 3:00–4:00 | Quantization engineering | `models/models.json` → calibration ablation + layer sensitivity | Percentile beat MinMax. Keeping conv0 in FP32 (2% of FLOPs) takes the validation gap from −17 (MinMax) to −5.4 (Percentile) to −0.5 pts. The QDQ ONNX feeds TensorRT directly. |
| 4:00–6:00 | Jetson sizing | *Jetson sizing* tab: YOLOv8n preset, drag streams 8 → 24, toggle FP32 / INT8 | FP32: compute-bound (5/6/13 streams). INT8: the bottleneck moves to NVDEC decode. The cheapest tier that fits is recommended. Every number links to a source. |
| 6:00–7:30 | Bandwidth & cost | *Bandwidth & cost* tab: switch link fibre → 5G → satellite, raise events/hour | ≈17,000× less uplink. Payback in days. Even with 0 €/GB LAN, the GPU and storage savings remain. |
| 7:30–9:30 | **Live edge → server** | Terminal: `python -m jetson_sim demo` ; browser → `http://127.0.0.1:8765/#live` | Watch: arc fault (spark + impact) → CRITICAL fused event. Camera goes blind → audio-only events flagged `degraded`. WAN outage → buffered, flushed in order. INT8 drift → shadow check escalates to FP32. Thermal ramp → load level 1 → 2 → recovery. |
| 9:30–10:00 | Proof + close | `python -m pytest -q` (48 passed, ~20 s) | 48 verification tests, including 12 on real public data. If asked "does it work on real data?", show the real-data slide or the website's *Real data* section. Next step: `scripts/jetson/run_trt.sh` on a real Orin replaces modelled efficiency with measured. |

**Fallback plan if something breaks live.** `results/demo_summary.json`, `docs/demo_mosaic.gif` and `docs/figures/demo_timeline.png` are pre-recorded.
The web UI also works offline from `web/index.html`, because the data is embedded in `web/data.js`.

**Likely questions**
- *Why not YOLO?* The harness is model-agnostic (ONNX in, metrics out). The sizing calculator ships YOLOv8n/s/m presets. The pre-analysis CNN is deliberately tiny because its job is to *filter*, not to identify.
- *Did you beat anything published?* Yes, two baselines.
  - DCASE 2020 Task 2 machine-fault detection: 0.821 vs 0.735 mean AUC, higher on 6/6 machine types. It uses no neural network, about 0.5 ms per clip, and the number is from a second test sample never used for design choices.
  - ESC-50: 85.2% at INT8 vs 81.3% for human listeners, with the threshold chosen by nested cross-validation.
  - Be upfront that these are the official baselines, not the state of the art, and that MVTec's PatchCore WRN-50 (6× the parameters) is not beaten.
- *Are the Jetson numbers real?* They are projections from datasheets with an editable efficiency factor, and they are labelled as such everywhere. `calibrate_from_trt.py` turns one trtexec run into measured efficiency.
- *Why is the CPU INT8 speed-up only about 1.2–1.6×?* The host CPU has no VNNI/AMX. On Orin, INT8 runs on tensor cores and the DLA, and the sizing model uses 2× FP16 throughput for INT8.
- *False positives?* The demo scores itself: 100% incident recall, 87% event precision outside the injected-drift window. The drift window shows *why* the shadow check exists.
