# KITTI 2D Multi-Object Detection & Tracking — Evaluation Report

**Date:** December 23, 2026  
**Project Root:** `E:\KITTI-Tracking-2D`  
**Target Classes:** `Car` (class 0), `Pedestrian` (class 1)  
**Benchmark:** Local frozen 4-drive held-out split from KITTI Tracking 2D training set (`image_02`, `label_02`) — *not* the official KITTI leaderboard test set.

---

## Executive Summary

We built, trained, verified, and evaluated a reproducible end-to-end 2D multi-object detection and tracking pipeline combining **YOLOv8n** (fine-tuned at `imgsz=960` with domain-appropriate augmentation) and a self-contained **ByteTrack** multi-object tracker using a constant-velocity Kalman filter and Hungarian assignment.

Key experimental results on the held-out `test` split (`0001, 0004, 0014, 0016` — 1,076 frames, 4,790 Car GT boxes, 2,326 Pedestrian GT boxes):

1. **Fine-tuning improves localization and precision dramatically:**
   - **Car:** `AP50–95` improved from **`0.411` → `0.554` (+14.3 pts)**; Precision @ `0.5` from **`0.874` → `0.925` (+5.1 pts)**.
   - **Pedestrian:** `AP50–95` improved from **`0.237` → `0.292` (+5.6 pts)**; `AP50` from **`0.591` → `0.626` (+3.5 pts)**; Precision @ `0.5` from **`0.776` → `0.929` (+15.3 pts)**.
2. **Fine-tuning + ByteTrack outperforms COCO-pretrained + ByteTrack on both classes:**
   - **Car:** `HOTA` **`55.24` → `62.60` (+7.36)**, `AssA` **`59.22` → `68.27` (+9.05)**, `IDF1` **`70.17` → `76.03` (+5.87)**, `IDSW` **`94` → `82` (-12.8%)**, `Frag` **`61` → `53` (-13.1%)**.
   - **Pedestrian:** `HOTA` **`42.96` → `45.35` (+2.39)**, `AssA` **`45.73` → `52.13` (+6.40)**, `MOTA` **`40.40` → `47.29` (+6.89)**, `IDF1` **`61.10` → `64.06` (+2.96)**, `IDSW` **`58` → `31` (-46.6%)**, `FP` **`417` → `104` (-75.1%)**.
3. **Controlled ByteTrack ablation (exact same cached detections, Kalman filter, init & buffer thresholds):**
   - **Pedestrian (`high_conf` → `bytetrack`):** `HOTA` **`36.66` → `45.35` (+8.69)**, `AssA` **`41.51` → `52.13` (+10.62)**, `IDF1` **`53.74` → `64.06` (+10.32)**, `MOTA` **`38.76` → `47.29` (+8.52)**, `Frag` **`136` → `74` (-45.6%)**, **+238 recovered TP frames** (`968` → `1,206`).
   - **Car (`high_conf` → `bytetrack`):** `HOTA` **`61.32` → `62.60` (+1.28)**, `MOTA` **`63.07` → `66.29` (+3.22)**, `IDF1` **`74.94` → `76.03` (+1.09)**, `Frag` **`92` → `53` (-42.4%)**, **+193 recovered TP frames** (`2,945` → `3,138`).

---

## 1. Environment & Dataset

### Hardware & Software

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 2060 (`6,143.7 MB` VRAM) |
| Python | `3.11.9` |
| PyTorch / CUDA | `torch 2.5.1+cu121`, `torchvision 0.20.1+cu121` |
| Detector / Tracker / Eval | `ultralytics 8.4.253`, `lap 0.5.14`, `trackeval 1.0.dev1` (w/ NumPy 2.x shim) |
| Vision / Math | `opencv-python 4.10.0`, `numpy 2.3.5`, `scipy 1.17.1`, `pandas 2.3.3` |

### Frozen Sequence-Level Split (`configs/splits.json`, seed `42`)

All 21 labeled KITTI Tracking sequences (`0000`–`0020`, `8,008` PNG images) were downloaded from the official `avg-kitti` S3 mirror, verified by exact archive byte size (`15,813,146,295` bytes), and split at the **drive level** (no frame leakage across splits):

| Split | Sequences | Frames | Empty Frames | Car Tracks | Car Boxes (Occ 1/2) | Ped Tracks | Ped Boxes (Occ 1/2) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Train (13)** | `0000, 0003, 0005, 0006, 0007, 0008, 0009, 0010, 0012, 0013, 0018, 0019, 0020` | 5,805 | 809 | 370 | 17,174 (4,590 / 2,694) | 112 | 7,229 (1,190 / 1,152) |
| **Val (4)** | `0002, 0011, 0015, 0017` | 1,127 | 14 | 76 | 5,336 (1,591 / 1,169) | 26 | 1,915 (383 / 272) |
| **Test (4)** | `0001, 0004, 0014, 0016` | 1,076 | 21 | 133 | 4,790 (2,167 / 968) | 29 | 2,326 (646 / 231) |
| **Total (21)** | `0000`–`0020` | **8,008** | **844** | **579** | **27,300** | **167** | **11,470** |

Raw `label_02` files were preserved untouched for TrackEval evaluation (retaining `Van`, `Person_sitting`, `DontCare`, truncation, and occlusion fields). YOLO labels were generated in `data/yolo/` using hardlinks to avoid duplicating image storage.

---

## 2. Methodology & Verification

### Detector Training (`configs/experiment.yaml`)

- **Model:** COCO-pretrained `yolov8n.pt` (2-class head: `Car`, `Pedestrian`)
- **Resolution & Precision:** `imgsz=960`, `amp=true`, `batch=12`, `workers=2`
- **Optimizer & Regularization:** `AdamW`, `lr0=0.002`, `lrf=0.05`, `weight_decay=0.0005`, `patience=10`
- **Deliberate Augmentation:** `fliplr=0.5`, `scale=0.25`, `translate=0.05`, mild HSV jitter (`h=0.01, s=0.3, v=0.3`). Disabled `flipud=0.0`, `mosaic=0.0`, `mixup=0.0`, and `copy_paste=0.0` to preserve road geometry and avoid shrinking distant pedestrians.
- **Inference Cache:** Raw detections cached once per drive at `conf=0.05`, `iou=0.6`, `max_det=300` so every tracker ablation receives identical boxes and scores.

### Tracker Design (`src/track.py`)

- Separate per-class tracker instances using an 8-state constant-velocity Kalman filter (`[cx, cy, a, h, vx, vy, va, vh]`) and Hungarian assignment (`scipy.optimize.linear_sum_assignment`).
- Shared fixed parameters: `high_thresh=0.5`, `low_thresh=0.1`, `new_track_thresh=0.55`, `match_thresh=0.8`, `low_match_thresh=0.5`, `track_buffer=30`, `min_box_area=10.0`.
- **`high_conf` mode:** Stage 1 association only (detections `>= 0.5`).
- **`bytetrack` mode:** Stage 1 (`>= 0.5`) plus Stage 2 recovery association between remaining unmatched tracks and low-confidence detections (`0.1 <= score < 0.5`).

### Evaluator Sanity Checks (`outputs/eval/trackeval_sanity_check.json`)

Verified on sequence `0000` (Car) via TrackEval's `Kitti2DBox` evaluator before scoring predictions:

| Sanity Test | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | Frag | CLR_TP | CLR_FN | CLR_FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Perfect GT replay | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 0 | 0 | 215 | 0 | 0 |
| 1 synthetic ID switch (track `6`) | 96.772 | 100.000 | 93.649 | 99.535 | 94.884 | 1 | 0 | 215 | 0 | 0 |
| 1 missed interval (5 frames) | 97.852 | 97.674 | 98.030 | 97.674 | 98.824 | 0 | 1 | 210 | 5 | 0 |

All assertions passed (`checks_passed: true`).

---

## 3. Training Results

### Pilot vs. Full Run

| Run | Batch | Epochs Run | Runtime | Peak VRAM | Val Precision | Val Recall | Val mAP50 | Val mAP50–95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pilot (`pilot_yolov8n`) | 4 | 1 | 15.7 min (`942.0 s`) | `1,108.1 MB` | 0.554 | 0.374 | 0.409 | 0.182 |
| **Full (`kitti_yolov8n`)** | **12** | **20 / 50** *(early-stopped)* | **4h 21m 31s** (`15,690.7 s`, ~`783 s/ep`) | **`3,093.3 MB`** | **0.812** | **0.593** | **0.678** | **0.379** |

### Validation Curve Highlights (`outputs/train/kitti_yolov8n/results.csv`)

| Epoch | Train Box Loss | Train Cls Loss | Val Box Loss | Val Cls Loss | Precision | Recall | mAP50 | mAP50–95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.278 | 1.067 | 1.486 | 1.110 | 0.768 | 0.583 | 0.649 | 0.356 |
| 2 | 1.167 | 0.906 | 1.564 | 1.167 | 0.815 | 0.552 | 0.673 | 0.365 |
| 6 | 1.000 | 0.705 | 1.549 | 1.044 | 0.795 | 0.584 | **0.681** | 0.362 |
| **10 (best)** | **0.917** | **0.622** | **1.448** | **1.024** | **0.813** | **0.594** | **0.678** | **0.379** |
| 16 | 0.826 | 0.533 | 1.518 | 1.019 | 0.843 | 0.583 | 0.667 | 0.371 |
| 20 (stop) | 0.787 | 0.497 | 1.557 | 1.183 | 0.817 | 0.530 | 0.590 | 0.328 |

Training losses declined continuously through epoch 20 while validation `mAP50–95` peaked at **epoch 10 (`0.3788`)**, confirming overfitting on the 13 correlated training drives after epoch 10. Early stopping (`patience: 10`) halted training cleanly at epoch 20 and retained `weights/best.pt` (epoch 10).

*Note: `outputs/kitti_yolov8n_report.json` reports `seconds_per_epoch: 313.81` because the script divided total elapsed time by the configured `50` epochs instead of the `20` epochs actually completed; true average was `~783 s/epoch` (~13.0 min).*

---

## 4. Frame-Level Detection Results (`test` split)

Ignore policy matching KITTI conventions: `Van` and `DontCare` ignored for `Car`; `Person_sitting` and `DontCare` ignored for `Pedestrian`. Operating threshold for Precision/Recall: `conf=0.50`, `IoU=0.50`.

| Class | Model | GT Boxes | Raw Preds (`≥0.05`) | AP50 | AP50–95 | Precision @ 0.5 | Recall @ 0.5 |
|---|---|---:|---:|---:|---:|---:|---:|
| **Car** | COCO-pretrained YOLOv8n | 4,790 | 15,209 | 0.7909 | 0.4107 | 0.8744 | **0.6804** |
| **Car** | **Fine-tuned YOLOv8n (ep 10)** | 4,790 | 6,304 | **0.7990** | **0.5539** | **0.9250** | 0.6777 |
| **Pedestrian** | COCO-pretrained YOLOv8n | 2,326 | 5,781 | 0.5909 | 0.2369 | 0.7764 | **0.5585** |
| **Pedestrian** | **Fine-tuned YOLOv8n (ep 10)** | 2,326 | 2,669 | **0.6256** | **0.2924** | **0.9291** | 0.4226 |

Inference latency (end-to-end caching across 1,076 frames incl. disk I/O):
- `pretrained`: `108.6 s` (**9.91 FPS**)
- `finetuned`: `87.6 s` (**12.28 FPS**)

---

## 5. Multi-Object Tracking Results (TrackEval `Kitti2DBox`, `test` split)

### Combined Metrics (All 4 Held-Out Drives)

| Class | Run | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | Frag | CLR_TP | CLR_FN | CLR_FP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Car** | `pretrained_bytetrack` | 55.240 | 52.770 | 59.222 | 65.220 | 70.165 | 94 | 61 | 3,141 | 1,146 | 251 |
| **Car** | `finetuned_high_conf` | 61.319 | 55.275 | **68.395** | 63.074 | 74.943 | **78** | 92 | 2,945 | 1,342 | **163** |
| **Car** | **`finetuned_bytetrack`** | **62.596** | **57.764** | 68.266 | **66.293** | **76.031** | 82 | **53** | **3,138** | **1,149** | 214 |
| **Pedestrian** | `pretrained_bytetrack` | 42.956 | **40.506** | 45.730 | 40.397 | 61.100 | 58 | 58 | **1,390** | **875** | 417 |
| **Pedestrian** | `finetuned_high_conf` | 36.655 | 32.392 | 41.507 | 38.764 | 53.739 | 33 | 136 | 968 | 1,297 | **57** |
| **Pedestrian** | **`finetuned_bytetrack`** | **45.345** | 39.470 | **52.125** | **47.285** | **64.056** | **31** | **74** | 1,206 | 1,059 | 104 |

### Per-Sequence Breakdown — Car

| Seq | Run | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | Frag | TP / FN / FP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0001` | `pretrained_bytetrack` | 61.262 | 58.061 | 65.505 | 71.039 | 79.655 | 38 | 30 | 1838 / 434 / 186 |
| `0001` | `finetuned_high_conf` | 67.706 | 63.088 | 72.930 | 71.567 | 81.814 | 36 | 45 | 1746 / 526 / 84 |
| `0001` | **`finetuned_bytetrack`** | **69.023** | **65.445** | **73.098** | **75.000** | **82.943** | **35** | **25** | 1847 / 425 / 108 |
| `0004` | `pretrained_bytetrack` | 64.982 | 68.273 | 62.502 | 79.427 | 81.670 | **21** | 10 | 638 / 130 / 7 |
| `0004` | `finetuned_high_conf` | 68.268 | 73.029 | 63.945 | 80.339 | 82.188 | 33 | 17 | 654 / 114 / 4 |
| `0004` | **`finetuned_bytetrack`** | **71.334** | **76.486** | **66.657** | **84.766** | **84.799** | 36 | **8** | 693 / 75 / 6 |
| `0014` | `pretrained_bytetrack` | 49.973 | 45.199 | 56.260 | 55.961 | **70.672** | 22 | 4 | 270 / 141 / 18 |
| `0014` | `finetuned_high_conf` | 50.312 | 46.673 | 54.502 | 54.501 | 62.133 | 8 | 14 | 234 / 177 / 2 |
| `0014` | **`finetuned_bytetrack`** | **54.236** | **50.653** | **58.331** | **59.611** | 66.467 | **8** | **3** | 255 / 156 / 2 |
| `0016` | `pretrained_bytetrack` | 18.023 | **30.006** | 10.861 | **40.909** | 25.020 | 13 | 17 | 395 / 441 / 40 |
| `0016` | `finetuned_high_conf` | **36.272** | 24.802 | **53.327** | 28.349 | **50.164** | **1** | **16** | 311 / 525 / 73 |
| `0016` | `finetuned_bytetrack` | 33.904 | 26.704 | 43.468 | 28.947 | 48.081 | 3 | 17 | 343 / 493 / 98 |

### Per-Sequence Breakdown — Pedestrian

| Seq | Run | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | Frag | TP / FN / FP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0001` | `pretrained_bytetrack` | 23.520 | 22.542 | 24.644 | 27.358 | **45.070** | 1 | 2 | 33 / 73 / 3 |
| `0001` | `finetuned_high_conf` | 21.504 | 19.772 | 23.417 | 23.585 | 37.879 | 1 | 0 | 26 / 80 / 0 |
| `0001` | **`finetuned_bytetrack`** | **23.576** | **22.587** | **24.647** | **27.358** | 42.647 | 1 | **0** | 30 / 76 / 0 |
| `0004` | `pretrained_bytetrack` | **25.749** | **22.630** | 29.642 | -34.375 | **29.412** | 10 | 2 | 30 / 34 / 42 |
| `0004` | `finetuned_high_conf` | 16.470 | 8.683 | **31.330** | **10.938** | 21.918 | **0** | **0** | 8 / 56 / 1 |
| `0004` | `finetuned_bytetrack` | 12.275 | 8.503 | 17.900 | 7.812 | 16.438 | 2 | 1 | 8 / 56 / 1 |
| `0014` | `pretrained_bytetrack` | **14.977** | **35.336** | 6.427 | -10.744 | **19.355** | 25 | 13 | 54 / 67 / 42 |
| `0014` | `finetuned_high_conf` | 3.011 | 5.993 | 1.625 | **2.479** | 6.061 | 8 | **4** | 11 / 110 / 0 |
| `0014` | `finetuned_bytetrack` | 8.294 | 9.825 | **7.166** | 0.000 | 11.189 | 8 | 5 | 15 / 106 / 7 |
| `0016` | `pretrained_bytetrack` | 45.417 | 42.576 | 48.560 | 46.657 | 65.474 | 22 | **41** | 1273 / 701 / 330 |
| `0016` | `finetuned_high_conf` | 38.750 | 35.371 | 42.480 | 42.705 | 57.365 | 24 | 132 | 923 / 1051 / 56 |
| `0016` | **`finetuned_bytetrack`** | **48.065** | **43.092** | **53.640** | **52.533** | **68.383** | **20** | 68 | 1153 / 821 / 96 |

---

## 6. Val-Set Threshold Tuning & Camera-Motion Compensation (CMC) Ablation

### Validation-Set Threshold Sweep (`outputs/eval/val_threshold_tuning.json`)

Swept 12 ByteTrack threshold combinations on the frozen `val` split (`0002, 0011, 0015, 0017`, never touching `test`):
- **Default config (`high=0.50, new=0.55, low=0.10`):** `mean_HOTA = 47.204` (`Car = 56.010`, `Ped = 38.398`)
- **Best `val` config (`high=0.35, new=0.40, low=0.05`):** **`mean_HOTA = 48.683` (+1.479)** (`Car = 58.068`, `Ped = 39.298`)

### Full Combined Test Comparison (All 6 Configurations, Official TrackEval)

| Class | Configuration | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | Frag | CLR_TP / FN / FP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Car** | `pretrained_bytetrack` | 55.240 | 52.770 | 59.222 | 65.220 | 70.165 | 94 | 61 | 3141 / 1146 / 251 |
| **Car** | `finetuned_high_conf` | 61.319 | 55.275 | 68.395 | 63.074 | 74.943 | 78 | 92 | 2945 / 1342 / **163** |
| **Car** | `finetuned_bytetrack` (default) | 62.596 | 57.764 | 68.266 | 66.293 | 76.031 | 82 | 53 | 3138 / 1149 / 214 |
| **Car** | `finetuned_bytetrack_cmc` (default + CMC) | 64.757 | 57.703 | **73.049** | 67.390 | 79.134 | **21** | **49** | 3124 / 1163 / 214 |
| **Car** | `finetuned_tuned_bytetrack` (`val`-tuned) | 63.941 | 60.027 | 68.627 | 68.836 | 77.957 | 108 | 55 | **3410** / **877** / 351 |
| **Car** | **`finetuned_tuned_bytetrack_cmc`** (`val`-tuned + CMC) | **65.860** | **60.275** | 72.452 | **70.469** | **80.760** | 29 | 50 | 3407 / 880 / 357 |
| **Pedestrian** | `pretrained_bytetrack` | 42.956 | 40.506 | 45.730 | 40.397 | 61.100 | 58 | **58** | 1390 / 875 / 417 |
| **Pedestrian** | `finetuned_high_conf` | 36.655 | 32.392 | 41.507 | 38.764 | 53.739 | 33 | 136 | 968 / 1297 / **57** |
| **Pedestrian** | `finetuned_bytetrack` (default) | 45.345 | 39.470 | **52.125** | 47.285 | 64.056 | 31 | 74 | 1206 / 1059 / 104 |
| **Pedestrian** | **`finetuned_bytetrack_cmc`** (default + CMC) | **45.382** | 39.553 | 52.102 | 47.506 | **64.264** | **26** | 70 | 1208 / 1057 / 106 |
| **Pedestrian** | `finetuned_tuned_bytetrack` (`val`-tuned) | 44.061 | 43.681 | 44.573 | 51.611 | 60.068 | 47 | 83 | 1400 / 865 / 184 |
| **Pedestrian** | `finetuned_tuned_bytetrack_cmc` (`val`-tuned + CMC) | 43.824 | **43.747** | 44.028 | **51.788** | 59.548 | 49 | 85 | **1403** / **862** / 181 |

**Key findings from CMC & threshold tuning:**
- **CMC cuts Car ID switches by 74.4%** on default thresholds (`82 → 21`: `0001: 35→12`, `0004: 36→5`, `0014: 8→1`, static `0016: 3→3` unchanged) and **73.1%** on `val`-tuned thresholds (`108 → 29`), lifting Car `HOTA` to **`65.860`** (+10.62 pts over COCO-pretrained baseline), `MOTA` to **`70.469`**, and `IDF1` to **`80.760`**. On sequence `0004`, Car achieved **`78.794 HOTA`, `89.714 MOTA`, `94.347 IDF1`, and only `3 IDSW`**.
- **DetA vs. AssA trade-off on Pedestrian:** Lowering `high_thresh` to `0.35` recovers **+195 Pedestrian TP frames** (`1,208 → 1,403`), boosting `DetA` (`39.55 → 43.75`), `MOTA` (`47.51 → 51.79`), and improving *every* moving drive (`0001`: `23.6 → 26.7 HOTA`, `0004`: `12.3 → 16.0`, `0014`: `8.3 → 16.9`). On crowded static drive `0016`, lower thresholds admitted more ambiguous boxes (`IDSW 20 → 35`), slightly lowering aggregate Pedestrian `HOTA` (`45.38 → 43.82`). Per-class thresholds would capture both gains cleanly.

### Visual Comparison Artifacts (`outputs/visuals/`)

| Artifact | What It Shows |
|---|---|
| `outputs/visuals/0016_finetuned_high_conf_vs_finetuned_bytetrack.mp4` | 209-frame stacked video: `high_conf` vs. `bytetrack` pedestrian occlusion recovery |
| `outputs/visuals/0016_finetuned_high_conf_vs_finetuned_bytetrack_montage.png` | Keyframes `[62, 103, 123]` showing recovered tracks |
| `outputs/visuals/0001_finetuned_bytetrack_vs_finetuned_bytetrack_cmc.mp4` | 447-frame stacked video: moving-camera `bytetrack` (35 IDSW) vs. `bytetrack + CMC` (12 IDSW) |
| `outputs/visuals/0001_finetuned_bytetrack_vs_finetuned_bytetrack_cmc_montage.png` | Keyframes `[231, 257, 283]` showing ego-motion ID stability |

---

## 7. Robustness Analysis (Aggregated Across Test Drives)

### Occlusion & Reappearance ID Recovery

| Class | Metric | `finetuned_high_conf` | `finetuned_bytetrack` | Delta |
|---|---|---:|---:|---:|
| **Car** | Occ 0 (visible) recall | `1275 / 1545` (**0.825**) | `1332 / 1545` (**0.862**) | +3.7 pts |
| **Car** | Occ 1 (partly) recall | `1583 / 2167` (**0.731**) | `1710 / 2167` (**0.789**) | +5.8 pts |
| **Car** | Occ 2 (largely) recall | `514 / 968` (**0.531**) | `548 / 968` (**0.566**) | +3.5 pts |
| **Car** | Occ 3 (unknown) recall | `31 / 110` (**0.282**) | `44 / 110` (**0.400**) | +11.8 pts |
| **Car** | Post-occlusion ID recovery | `46 / 49` (**0.939**) | `51 / 53` (**0.962**) | +2.3 pts |
| **Pedestrian** | Occ 0 (visible) recall | `829 / 1432` (**0.579**) | `1009 / 1432` (**0.705**) | +12.6 pts |
| **Pedestrian** | Occ 1 (partly) recall | `317 / 646` (**0.491**) | `399 / 646` (**0.618**) | +12.7 pts |
| **Pedestrian** | Occ 2 (largely) recall | `92 / 231` (**0.398**) | `113 / 231` (**0.489**) | +9.1 pts |
| **Pedestrian** | Occ 3 (unknown) recall | `1 / 17` (**0.059**) | `9 / 17` (**0.529**) | +47.0 pts |
| **Pedestrian** | Post-occlusion ID recovery | `32 / 37` (**0.865**) | `41 / 45` (**0.911**) | +4.6 pts |

### Object Scale & Rapid Scale-Shift ID Continuity

| Class | Metric | `finetuned_high_conf` | `finetuned_bytetrack` | Delta |
|---|---|---:|---:|---:|
| **Car** | Large (`≥100 px`) recall | `632 / 737` (**0.858**) | `669 / 737` (**0.908**) | +5.0 pts |
| **Car** | Medium (`40–100 px`) recall | `1801 / 2318` (**0.777**) | `1902 / 2318` (**0.821**) | +4.4 pts |
| **Car** | Small (`<40 px`) recall | `970 / 1735` (**0.559**) | `1063 / 1735` (**0.613**) | +5.4 pts |
| **Car** | Stable scale ID kept | `2551 / 2609` (**0.978**) | `2791 / 2860` (**0.976**) | -0.2 pts |
| **Car** | Rapid scale shift (`|Δlog h| ≥ 0.08`) ID kept | `549 / 552` (**0.995**) | `585 / 587` (**0.997**) | +0.2 pts |
| **Pedestrian** | Large (`≥100 px`) recall | `659 / 1014` (**0.650**) | `857 / 1014` (**0.845**) | +19.5 pts |
| **Pedestrian** | Medium (`40–100 px`) recall | `580 / 1279` (**0.453**) | `673 / 1279` (**0.526**) | +7.3 pts |
| **Pedestrian** | Small (`<40 px`) recall | `0 / 33` (**0.000**) | `0 / 33` (**0.000**) | 0.0 pts |
| **Pedestrian** | Stable scale ID kept | `976 / 1006` (**0.970**) | `1322 / 1379` (**0.959**) | -1.1 pts |
| **Pedestrian** | Rapid scale shift (`|Δlog h| ≥ 0.08`) ID kept | `11 / 11` (**1.000**) | `11 / 12` (**0.917**) | -8.3 pts |

### Foreground-Masked Ego-Motion Proxy

Median normalized optical-flow displacement (background pixels only, normalized by image diagonal):

| Sequence | Estimated Frames | Failed Frames | Median Norm. Disp. | P90 Norm. Disp. | Scene Motion Profile |
|---|---:|---:|---:|---:|---|
| `0001` | 446 | 1 | `0.00655` | `0.01172` | Moving ego-vehicle |
| `0004` | 313 | 1 | `0.00673` | `0.01315` | Moving ego-vehicle |
| `0014` | 105 | 1 | `0.00676` | `0.03057` | Moving ego-vehicle (turns) |
| `0016` | 208 | 1 | `0.00002` | `0.00003` | Nearly static camera |

---

## 8. Limitations & Recommended Next Steps

1. **Small held-out test set & pedestrian concentration:** Although the split is balanced across drives, sequence `0016` (nearly static camera) holds the majority of Pedestrian GT instances (`1,974 / 2,326` boxes). Moving-camera Pedestrian counts in `0001`, `0004`, and `0014` are small, so aggregate Pedestrian scores are dominated by `0016`.
2. **Tiny pedestrians (`<40 px` height):** Both tracking modes achieved `0/33` recall on `<40 px` pedestrians. Training at a higher input resolution (e.g., `imgsz=1280` matching KITTI's `1242×375` native width) or adding a larger backbone (`yolov8s`) would directly target distant/small pedestrians.
3. **Shared class thresholds:** Using a single threshold for both classes created a `DetA`/`AssA` trade-off on crowded `0016` pedestrians; **per-class thresholds** (`high_thresh=0.35` for Car, `0.45–0.50` for Pedestrian) would combine Car's `65.86 HOTA` with Pedestrian's `45.38 HOTA` / `52.10 AssA`.
4. **Translation-only CMC:** Our foreground-masked optical-flow CMC uses median `(dx, dy)` translation; upgrading to full affine/homography (`cv2.estimateAffinePartial2D` + RANSAC) could further help sharp yaw turns.
5. **Local split vs. official leaderboard:** All scores reflect our local frozen 4-drive split, not KITTI's hidden 29-sequence test server.
6. **Cyclist excluded:** Intentionally left out of the deadline scope to match KITTI's official 2D tracking benchmark classes (`Car`, `Pedestrian`).

---

## 9. Artifact Index & Reproduction

| Artifact | Path |
|---|---|
| Config & split manifest | `configs/experiment.yaml`, `configs/splits.json` |
| Best fine-tuned weights | `outputs/train/kitti_yolov8n/weights/best.pt` |
| Training logs & curves | `outputs/train/kitti_yolov8n/results.csv`, `results.svg`, `BoxPR_curve.svg` |
| TrackEval sanity check | `outputs/eval/trackeval_sanity_check.json` |
| Cached detections | `outputs/detections/{pretrained,finetuned}/` |
| Track predictions (KITTI format) | `outputs/tracks/{pretrained_bytetrack,finetuned_high_conf,finetuned_bytetrack}/` |
| Detection reports | `outputs/eval/det_{pretrained,finetuned}_test.json` |
| Tracking reports | `outputs/eval/track_{pretrained_bytetrack,finetuned_high_conf,finetuned_bytetrack}_test.json` |
| Robustness reports | `outputs/eval/robustness_{finetuned_high_conf,finetuned_bytetrack}_test.json` |

### Full Reproduction Commands

```powershell
cd E:\KITTI-Tracking-2D
python src/inventory_and_split.py --config configs/experiment.yaml
python src/evaluate_tracking.py --config configs/experiment.yaml --sanity-check --sanity-seq 0000
python src/prepare_yolo.py --config configs/experiment.yaml
python src/train_detector.py --config configs/experiment.yaml --batch 12 --epochs 50
python src/detect_and_cache.py --model yolov8n.pt --tag pretrained --split test --coco-map
python src/detect_and_cache.py --model outputs/train/kitti_yolov8n/weights/best.pt --tag finetuned --split test
python src/track.py --det-dir outputs/detections/pretrained --mode bytetrack --split test
python src/track.py --det-dir outputs/detections/finetuned --mode high_conf --split test
python src/track.py --det-dir outputs/detections/finetuned --mode bytetrack --split test
python src/evaluate_detection.py --det-dir outputs/detections/pretrained --split test --conf-thresh 0.5
python src/evaluate_detection.py --det-dir outputs/detections/finetuned --split test --conf-thresh 0.5
python src/evaluate_tracking.py --pred-dir outputs/tracks/pretrained_bytetrack --split test
python src/evaluate_tracking.py --pred-dir outputs/tracks/finetuned_high_conf --split test
python src/evaluate_tracking.py --pred-dir outputs/tracks/finetuned_bytetrack --split test
python src/robustness.py --pred-dir outputs/tracks/finetuned_high_conf --split test
python src/robustness.py --pred-dir outputs/tracks/finetuned_bytetrack --split test
```
