"""Frame-level 2D object detection evaluation (AP50, AP50-95, Precision, Recall).

Local AP protocol (per-class distractors and DontCare ignored using IoU):
  - For Car: `Van` and `DontCare` boxes are ignored (predictions matching them are neither TP nor FP).
  - For Pedestrian: `Person_sitting` and `DontCare` boxes are ignored.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import yaml

from kitti_io import read_kitti_labels


def compute_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float32)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    union = area_a + area_b - inter
    return np.where(union > 0.0, inter / union, 0.0)


def compute_ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    recall_points = np.linspace(0.0, 1.0, 101)
    inds = np.searchsorted(mrec, recall_points, side="left")
    return float(np.mean(mpre[inds]))


def evaluate_class_ap(
    gt_by_key: Dict[Tuple[str, int], np.ndarray],
    ig_by_key: Dict[Tuple[str, int], np.ndarray],
    preds: List[Tuple[str, int, float, np.ndarray]],
    iou_thresh: float,
) -> Tuple[float | None, np.ndarray, np.ndarray, np.ndarray]:
    n_gt = sum(len(v) for v in gt_by_key.values())
    if n_gt == 0:
        return None, np.zeros((0,)), np.zeros((0,)), np.zeros((0,))
    if not preds:
        return 0.0, np.zeros((0,)), np.zeros((0,)), np.zeros((0,))

    preds_sorted = sorted(preds, key=lambda x: x[2], reverse=True)
    matched = {k: np.zeros(len(v), dtype=bool) for k, v in gt_by_key.items()}

    tps = []
    fps = []
    scores = []
    for seq_id, frame_idx, score, box in preds_sorted:
        key = (seq_id, frame_idx)
        gts = gt_by_key.get(key)
        igs = ig_by_key.get(key)
        best_iou = 0.0
        best_j = -1
        if gts is not None and len(gts) > 0:
            ious = compute_iou(box, gts)
            eligible = np.flatnonzero(~matched[key])
            if len(eligible):
                best_j = int(eligible[np.argmax(ious[eligible])])
                best_iou = float(ious[best_j])

        if best_iou >= iou_thresh and best_j >= 0:
            matched[key][best_j] = True
            tps.append(1.0)
            fps.append(0.0)
            scores.append(score)
        else:
            # Check ignore regions (Van, Person_sitting, DontCare)
            ignored = False
            if igs is not None and len(igs) > 0:
                ig_ious = compute_iou(box, igs)
                if float(np.max(ig_ious)) >= iou_thresh:
                    ignored = True
            if not ignored:
                tps.append(0.0)
                fps.append(1.0)
                scores.append(score)

    if not tps:
        return 0.0, np.zeros((0,)), np.zeros((0,)), np.zeros((0,))
    tp_cum = np.cumsum(tps)
    fp_cum = np.cumsum(fps)
    recalls = tp_cum / float(n_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
    ap = compute_ap_101(recalls, precisions)
    return ap, recalls, precisions, np.array(scores)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frame-level detection metrics on KITTI.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--det-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--conf-thresh", type=float, default=0.5, help="Operating threshold for P/R")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with Path(cfg["data"]["splits_path"]).open("r", encoding="utf-8") as f:
        split_data = json.load(f)

    seq_ids = split_data["splits"][args.split]
    label_dir = Path(cfg["data"]["label_dir"])
    ignore_map = cfg["evaluation"]["ignore_classes"]
    target_classes = list(cfg["data"]["target_classes"].keys())
    iou_list = [round(x, 2) for x in np.arange(0.50, 0.96, 0.05)]

    report: Dict = {"det_dir": str(args.det_dir), "split": args.split, "conf_thresh": args.conf_thresh, "classes": {}}

    for cls_name in target_classes:
        ig_types = set(ignore_map.get(cls_name, ["DontCare"]))
        gt_by_key: Dict[Tuple[str, int], np.ndarray] = {}
        ig_by_key: Dict[Tuple[str, int], np.ndarray] = {}
        preds: List[Tuple[str, int, float, np.ndarray]] = []

        for seq_id in seq_ids:
            lbls = read_kitti_labels(label_dir / f"{seq_id}.txt")
            fg_tmp = defaultdict(list)
            ig_tmp = defaultdict(list)
            for l in lbls:
                if l.obj_type == cls_name:
                    fg_tmp[l.frame].append(l.bbox_xyxy)
                elif l.obj_type in ig_types:
                    ig_tmp[l.frame].append(l.bbox_xyxy)
            for fr, boxes in fg_tmp.items():
                gt_by_key[(seq_id, fr)] = np.array(boxes, dtype=np.float32)
            for fr, boxes in ig_tmp.items():
                ig_by_key[(seq_id, fr)] = np.array(boxes, dtype=np.float32)

            with (args.det_dir / f"{seq_id}.json").open("r", encoding="utf-8") as f:
                det_data = json.load(f)
            for fr_str, dets in det_data["frames"].items():
                fr = int(fr_str)
                for d in dets:
                    if d["class"] == cls_name:
                        preds.append((seq_id, fr, float(d["score"]), np.array(d["bbox"], dtype=np.float32)))

        aps = []
        pr_info = {"precision": 0.0, "recall": 0.0 if gt_by_key else None}
        for iou_t in iou_list:
            ap, recs, precs, scores = evaluate_class_ap(gt_by_key, ig_by_key, preds, iou_t)
            aps.append(ap)
            if abs(iou_t - 0.50) < 1e-6 and len(scores) > 0:
                keep = scores >= args.conf_thresh
                if np.any(keep):
                    idx = int(np.where(keep)[0][-1])
                    pr_info = {"precision": round(float(precs[idx]), 4), "recall": round(float(recs[idx]), 4)}
                else:
                    pr_info = {"precision": 0.0, "recall": 0.0}

        report["classes"][cls_name] = {
            "num_gt": sum(len(v) for v in gt_by_key.values()),
            "num_preds": len(preds),
            "AP50": round(aps[0], 4) if aps[0] is not None else None,
            "AP50_95": round(float(np.mean(aps)), 4) if aps[0] is not None else None,
            **pr_info,
        }

    out_path = Path(cfg["project"]["root"]) / "outputs" / "matching_corrections" / "eval" / f"det_{args.det_dir.name}_{args.split}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"Saved detection report to {out_path}")


if __name__ == "__main__":
    main()

