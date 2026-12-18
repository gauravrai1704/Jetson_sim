# Verification tests (36, `python -m pytest -q`)

| # | Test | What it proves | Requirement |
|---|---|---|---|
| 1 | `test_video_is_bit_reproducible` | same seed → identical frames; different seed → different | reproducibility |
| 2 | `test_video_classes_have_physical_signatures` | jam has less motion than normal; sparks saturate pixels | data validity |
| 3 | `test_audio_windows_are_valid` | 1 s, float32, bounded, non-silent for all 5 classes | data validity |
| 4 | `test_logmel_shape_and_normalisation` | 1×40×32, zero-mean unit-variance | pre-processing |
| 5 | `test_video_tensor_agc_is_exposure_invariant` | AGC removes 2× under-exposure | robustness |
| 6–7 | `test_models_are_valid_onnx_and_output_probabilities[video,audio]` | ONNX checker passes; FP32 + INT8 output valid distributions | model export |
| 8 | `test_int8_model_is_qdq_and_smaller` | INT8 graph has Q/DQ nodes (TensorRT explicit quantization); < 40% of FP32 size | quantization |
| 9 | `test_int8_accuracy_delta_within_budget` | unseen seeds: FP32 ≥ 85%, Δacc ≤ 3 pts, agreement ≥ 93% | **accuracy delta** |
| 10 | `test_streaming_run_reports_complete_metrics` | harness returns FPS, p50 ≤ p95 ≤ p99, RAM, RTF, gating | **FPS / latency / RAM** |
| 11 | `test_published_results_schema` | committed results contain both precisions + accuracy blocks | reproducibility |
| 12 | `test_utilisation_is_monotonic_in_streams` | more streams → strictly more utilisation | sizing sanity |
| 13 | `test_bigger_tier_never_sustains_fewer_streams` | Nano ≤ NX ≤ AGX for all precisions | sizing sanity |
| 14 | `test_int8_sustains_at_least_as_many_streams_as_fp32` | precision ordering | sizing sanity |
| 15 | `test_recommendation_is_cheapest_fit_and_scales_out` | cheapest fitting tier; multi-unit when nothing fits | sizing logic |
| 16 | `test_bandwidth_matches_hand_calculation` | 1×1080p H.265 = 3.2 Mbit/s = 1036.8 GB/month; heartbeat-only edge rate | **bandwidth maths** |
| 17 | `test_default_scenario_cuts_uplink_by_over_99_percent_and_pays_back` | > 99% reduction, payback < 12 months | cost claim |
| 18 | `test_no_payback_when_edge_saves_nothing` | estimator reports no payback when there is no saving (not a fake one) | cost honesty |
| 19 | `test_every_assumption_is_sourced` | every number references an https source | **cited assumptions** |
| 20 | `test_js_python_parity` | web calculator == Python calculator on 4 scenarios | UI correctness |
| 21 | `test_debouncer_needs_k_of_n` | flicker is suppressed; low confidence never confirms | fusion |
| 22 | `test_cross_modal_rule_fuses_with_noisy_or` | spark+impact → critical electrical_arc_fault; noisy-OR maths; schema-valid | **sensor fusion** |
| 23 | `test_cooldown_reports_a_persisting_situation_once` | a 20 s intrusion → 1 event, not 300 | bandwidth |
| 24 | `test_degraded_partner_modality_is_flagged_and_discounted` | audio-only event flagged + confidence × 0.85 | fallback |
| 25 | `test_precision_ladder_escalates_only_on_drift` | no false escalation at 100% agreement; INT8→FP16→FP32 on drift | **failure fallback** |
| 26 | `test_load_shedder_degrades_and_recovers_with_hysteresis` | overload → stride×2; recovery; thermal pins level; lowest-priority streams shed | **failure fallback** |
| 27 | `test_sensor_health_detects_camera_and_mic_failures` | blind / saturated / frozen camera; dead / clipping mic | **failure fallback** |
| 28 | `test_store_and_forward_keeps_order_across_outage` | nothing lost or reordered across a link outage | **failure fallback** |
| 29 | `test_store_and_forward_evicts_least_severe_first` | a full buffer never drops a critical alarm | **failure fallback** |
| 30 | `test_event_contract_validation` | schema rejects bad severity / confidence / missing / unknown fields | contract |
| 31 | `test_edge_to_server_roundtrip_with_outage` | real HTTP: outage buffered, flushed, counted; malformed rejected | integration |
| 32 | `test_live_demo_detects_scripted_incident_end_to_end` | full pipeline with real INT8 models detects the scripted arc fault, > 1000× uplink reduction | **end-to-end** |
| 33 | `test_web_ui_renders_without_errors` | calculator page loads in headless Chromium, 3 tiers render, inputs re-compute | UI |
| 34 | `test_js_preprocessing_matches_python` | browser port (site/edge-sim.js) produces the same video tensor (≤1e-4) and log-mel (≤2e-3) as Python | parity |
| 35 | `test_js_port_accuracy_with_real_models` | browser pipeline through the real FP32/INT8 ONNX models: video ≥ 90%, audio ≥ 95%, INT8/FP32 agreement ≥ 90% | parity |
| 36 | `test_site_sources_present` | GitHub Pages sources wired (index, live demo, worker) | site |
