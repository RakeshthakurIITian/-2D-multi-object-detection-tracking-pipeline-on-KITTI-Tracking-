# KITTI tracking: matching corrections

All four historical held-out drives (0001, 0004, 0014, 0016), 1,076 frames. Values below are old → corrected. No weights, detections, thresholds or splits were changed. No further test-set selection was performed.

## 1. Detection scoring

Uses the highest-overlap unmatched target at each confidence-ranked prediction. Existing class-specific ignore boxes and the 0.05 cache cutoff are retained. P/R use confidence 0.5 and IoU 0.5. Local AP uses 101 recall samples.

| Detector | Class | AP50 | AP50–95 | Precision | Recall |
|---|---|---|---|---|---|
| pretrained | Car | 0.7909 → 0.792 | 0.4107 → 0.4109 | 0.8744 → 0.8747 | 0.6804 → 0.6806 |
| pretrained | Pedestrian | 0.5909 → 0.5964 | 0.2369 → 0.2379 | 0.7764 → 0.777 | 0.5585 → 0.5589 |
| finetuned | Car | 0.799 → 0.7992 | 0.5539 → 0.5539 | 0.925 → 0.925 | 0.6777 → 0.6777 |
| finetuned | Pedestrian | 0.6256 → 0.6418 | 0.2924 → 0.2955 | 0.9291 → 0.9291 | 0.4226 → 0.4226 |

## 2. Robustness scoring

Default fine-tuned ByteTrack without camera compensation. The middle column keeps the original tracks, isolating changes in measurement. The final column also changes tracker assignment. Fractions pool counts across drives. A closed event is visible → one or more partially/largely occluded frames → visible, with contiguous annotations. Recovery requires the same ID on the last visible frame before occlusion and first visible return. Missed returns count as failures. Unknown states, gaps and sequences ending during occlusion cannot establish a closed event. Scale continuity counts all consecutive eligible pairs; detailed JSON also reports both-endpoint coverage.

| Class | Measure | Historical scoring | Corrected scoring, old tracks | Corrected scoring, new tracks |
|---|---|---|---|---|
| Car | Visible recall | 1332/1545 (86.2%) | 1329/1545 (86.0%) | 1329/1545 (86.0%) |
| Car | Partial occlusion recall | 1710/2167 (78.9%) | 1568/2167 (72.4%) | 1567/2167 (72.3%) |
| Car | Large occlusion recall | 548/968 (56.6%) | 484/968 (50.0%) | 483/968 (49.9%) |
| Car | Small (<40 px) recall | 1063/1735 (61.3%) | 1031/1735 (59.4%) | 1028/1735 (59.3%) |
| Car | Same-ID recovery | 51/53 (96.2%) | 5/14 (35.7%) | 5/14 (35.7%) |
| Car | Rapid scale change: same ID | 585/587 (99.7%) | 578/630 (91.7%) | 578/630 (91.7%) |
| Pedestrian | Visible recall | 1009/1432 (70.5%) | 923/1432 (64.5%) | 923/1432 (64.5%) |
| Pedestrian | Partial occlusion recall | 399/646 (61.8%) | 288/646 (44.6%) | 288/646 (44.6%) |
| Pedestrian | Large occlusion recall | 113/231 (48.9%) | 6/231 (2.6%) | 6/231 (2.6%) |
| Pedestrian | Small (<40 px) recall | 0/33 (0.0%) | 0/33 (0.0%) | 0/33 (0.0%) |
| Pedestrian | Same-ID recovery | 41/45 (91.1%) | 18/45 (40.0%) | 18/45 (40.0%) |
| Pedestrian | Rapid scale change: same ID | 11/12 (91.7%) | 11/42 (26.2%) | 11/42 (26.2%) |

## 3. Tracking assignment

Maximize feasible matches, then minimize total distance. Apply the same rule to both association stages. Tracker thresholds, buffer, Kalman filter and optional camera translation match each archived configuration. TrackEval settings are unchanged. CMC means camera-motion compensation.

| Configuration | Class | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | Fragmentations |
|---|---|---|---|---|---|---|---|---|
| finetuned bytetrack cmc | Car | 64.757 → 64.757 | 57.703 → 57.703 | 73.049 → 73.049 | 67.39 → 67.39 | 79.134 → 79.134 | 21 → 21 | 49 → 49 |
| finetuned bytetrack cmc | Pedestrian | 45.382 → 45.367 | 39.553 → 39.542 | 52.102 → 52.082 | 47.506 → 47.506 | 64.264 → 64.264 | 26 → 26 | 70 → 70 |
| finetuned bytetrack | Car | 62.596 → 62.484 | 57.764 → 57.659 | 68.266 → 68.144 | 66.293 → 66.06 | 76.031 → 75.988 | 82 → 87 | 53 → 52 |
| finetuned bytetrack | Pedestrian | 45.345 → 45.33 | 39.47 → 39.459 | 52.125 → 52.105 | 47.285 → 47.285 | 64.056 → 64.056 | 31 → 31 | 74 → 74 |
| finetuned high conf | Car | 61.319 → 60.522 | 55.275 → 55.066 | 68.395 → 66.867 | 63.074 → 62.981 | 74.943 → 74.043 | 78 → 80 | 92 → 90 |
| finetuned high conf | Pedestrian | 36.655 → 37.563 | 32.392 → 32.403 | 41.507 → 43.564 | 38.764 → 38.985 | 53.739 → 56.248 | 33 → 29 | 136 → 134 |
| finetuned tuned bytetrack cmc | Car | 65.86 → 64.992 | 60.275 → 60.21 | 72.452 → 70.612 | 70.469 → 70.329 | 80.76 → 79.722 | 29 → 35 | 50 → 49 |
| finetuned tuned bytetrack cmc | Pedestrian | 43.824 → 43.637 | 43.747 → 42.654 | 44.028 → 44.752 | 51.788 → 50.419 | 59.548 → 60.636 | 49 → 53 | 85 → 75 |
| finetuned tuned bytetrack | Car | 63.941 → 62.622 | 60.027 → 60.104 | 68.627 → 65.723 | 68.836 → 68.999 | 77.957 → 76.483 | 108 → 106 | 55 → 55 |
| finetuned tuned bytetrack | Pedestrian | 44.061 → 43.882 | 43.681 → 42.588 | 44.573 → 45.324 | 51.611 → 50.243 | 60.068 → 61.21 | 47 → 51 | 83 → 73 |
| pretrained bytetrack | Car | 55.24 → 55.239 | 52.77 → 52.724 | 59.222 → 59.264 | 65.22 → 65.174 | 70.165 → 70.22 | 94 → 94 | 61 → 61 |
| pretrained bytetrack | Pedestrian | 42.956 → 44.238 | 40.506 → 40.406 | 45.73 → 48.593 | 40.397 → 40.353 | 61.1 → 62.746 | 58 → 63 | 58 → 60 |

## Verification

All six historical TrackEval summaries were checked against a replay of the saved original predictions. SHA-256 digests cover the original input cache files, tracking predictions and evaluation artifacts. Seven regression tests cover feasible assignment, duplicate or missing boxes, crowded frames, occlusion recovery and missing observations. These are repeat measurements on the historical test drives.
