# Verification tests (48, `python -m pytest -q`)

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
| 37 | `test_auroc_and_pauc_match_brute_force` | AUROC / DCASE pAUC equal brute-force pairwise counting, ties included | metrics |
| 38 | `test_tap_exposes_intermediate_and_prunes` | feature tap exposes intermediate tensors, prunes the head, makes batch dynamic | real-data tooling |
| 39 | `test_autoencoder_learns_and_exports_identically` | numpy AE learns (guards the dead-ReLU-bottleneck bug) and its ONNX export matches numpy | real-data tooling |
| 40 | `test_yamnet_frontend_shapes_and_mel_matrix` | YAMNet log-mel front-end: HTK mel matrix, DC bin excluded, 0.96 s patches | parity |
| 41 | `test_dcase_logmel_matches_librosa` | DCASE log-mel features match librosa (≤ 0.05 dB) | parity |
| 42 | `test_coreset_is_farthest_point_and_patch_features_shape` | PatchCore k-centre coreset covers data better than random; patch feature shapes | real-data tooling |
| 43 | `test_real_results_int8_within_budget` | real data: INT8 within 2 pts of FP32 on MVTec AD, D-Fire, factory CCTV, ESC-50 | **real data** |
| 44 | `test_real_results_machine_sound_and_motion_gate` | real data: machine-sound AUC above chance; motion gate on real CCTV (AUROC > 0.9, recall > 90%, skips > 20%) | **real data** |
| 45 | `test_mixed_precision_rescues_depthwise_audio_cnn` | real data: plain INT8 collapses YAMNet; label-free mixed precision restores ≥ 0.98 cosine with < 50% FLOPs in FP32 | **real data** |
| 46 | `test_pauc_is_the_official_dcase_definition` | pAUC equals `sklearn.metrics.roc_auc_score(max_fpr=0.1)`, the call in the official DCASE 2020 baseline (McClish-standardised) | metrics |
| 47 | `test_gauss_detector_catches_steady_and_transient_faults` | per-machine Gaussian detector flags both a spectral shift and a 20 ms click (AUROC > 0.95) | real-data tooling |
| 48 | `test_real_results_beat_published_baselines` | real data: beats the official DCASE 2020 baseline (AUC and pAUC, 6/6 machine types, unseen confirmation clips) and human listeners on ESC-50 at INT8; threshold from nested CV | **real data** |
