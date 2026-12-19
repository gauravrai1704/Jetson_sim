# Real public datasets (real-data track)

The core benchmark uses procedurally generated clips: they are reproducible, contain no personal data, and the ground truth is exact.
The real-data track asks a different question: **does the same edge recipe hold up on real recordings?**
The recipe is a pretrained or compact model, static INT8 QDQ with a label-free choice of calibration, latency measured at batch 1, and events instead of streams.

The five datasets below are downloaded on demand (`python -m jetson_sim.real fetch`) into `data/`, which is git-ignored.
**No dataset file is committed to this repository or included in the submission ZIP.** Only the measured results are: `results/real/*.json` and `docs/figures/real_data.png`.
Subsets are drawn with fixed seeds, and every downloaded file is listed in `data/<name>/MANIFEST.json`.

| Key | Dataset | What it is | Used for | Subset used here | Licence | Source (mirror used) |
|---|---|---|---|---|---|---|
| `dcase` | **DCASE 2020 Task 2 development set** = **MIMII** (Hitachi) + **ToyADMOS** (NTT) | Real recordings of factory machines: fan, pump, slider, valve, toy car, toy conveyor. Normal and anomalous (damaged / faulty) | Unsupervised machine-fault detection from sound | 600 normal training clips and about 400 test clips per machine type, stratified over machine IDs × normal/anomaly; plus `dcase_confirm`, a second disjoint ~400-clip test sample per type (seed 1) that is used only to report the final numbers | MIMII: CC BY-SA 4.0; ToyADMOS: see the original terms (mirror lists CC BY-NC-SA 4.0) | `LakoreAI/stgram-mfn-dcase2020-dev` on Hugging Face |
| `mvtec` | **MVTec AD** (MVTec Software GmbH, Munich) | High-resolution industrial inspection images with real defects | Unsupervised visual defect detection | 8 categories (bottle, cable, capsule, metal_nut, screw, transistor, grid, tile): 200 defect-free training images each, plus the full test sets | CC BY-NC-SA 4.0 | `TheoM55/mvtec_anomaly_detection` |
| `dfire` | **D-Fire** (Venâncio et al.) | Real fire and smoke images (surveillance, web, drones) with YOLO boxes | Fire / smoke alarm | 3,000 training images, plus the full official test split (4,306) | CC0 1.0 | `badsaarow/d-fire` |
| `cctv` | **IndustrialDetectionStaticCameras** (Rodríguez-Juan et al., *Applied Soft Computing* 2024) | 5 real static factory cameras, 6,485 frames, people / wheelbarrows / loads, each labelled moving or static | Motion gate on real footage; person-in-zone ("intrusion") | All | MIT | `jjldo21/IndustrialDetectionStaticCameras` |
| `esc50` | **ESC-50** (Piczak, ACM MM 2015) | 2,000 real environmental recordings in 50 classes (siren, glass breaking, fire crackling, chainsaw, engine, …) | Sound-event recognition with a pretrained audio CNN | All | CC BY-NC 3.0 | `ashraq/esc50` |

Pretrained models (downloaded, not committed):

| Model | Pretraining | Licence | Source |
|---|---|---|---|
| ResNet-18 (`microsoft/resnet-18`) | ImageNet-1k | Apache-2.0 | ONNX export `Xenova/resnet-18` |
| YAMNet | AudioSet (521 classes) | Apache-2.0 (original); ONNX export by Qualcomm AI Hub | `qaihub-public-assets` release v0.69.0 |

The non-commercial licences (CC BY-NC*) allow this research and challenge use. A commercial deployment would retrain on the customer's own recordings, which is the intended workflow anyway.

## Citations

- Purohit et al., *MIMII Dataset: Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection*, DCASE 2019.
- Koizumi et al., *ToyADMOS: A Dataset of Miniature-Machine Operating Sounds for Anomalous Sound Detection*, WASPAA 2019.
- Koizumi et al., *Description and Discussion on DCASE2020 Challenge Task2: Unsupervised Anomalous Sound Detection for Machine Condition Monitoring*, DCASE 2020.
- Bergmann et al., *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019.
- Roth et al., *Towards Total Recall in Industrial Anomaly Detection* (PatchCore), CVPR 2022.
- Venâncio et al., *An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices*, Neural Computing and Applications 2022 (D-Fire).
- Rodríguez-Juan et al., *A few-shot learning methodology for improving safety in industrial scenarios through universal self-supervised visual features and dense optical flow*, Applied Soft Computing 2024.
- Piczak, *ESC: Dataset for Environmental Sound Classification*, ACM Multimedia 2015.
- Gemmeke et al., *Audio Set*, ICASSP 2017; Howard et al., *MobileNets*, 2017 (YAMNet architecture).
- He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.
