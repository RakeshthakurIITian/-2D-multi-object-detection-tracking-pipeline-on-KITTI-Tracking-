"""Robustness analysis across occlusion, scale shifts, and ego-motion proxy.

Assigns matches and errors after full-sequence tracking so frame subsets never
artificially introduce trajectory gaps.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from track import iou_matrix, linear_assign
from kitti_io import KittiLabel, read_kitti_labels


def estimate_ego_motion_proxy(
    seq_img_dir: Path,
    fg_boxes_by_frame: Dict[int, List[Tuple[float, float, float, float]]],
) -> Dict[int, Optional[float]]:
    """Estimate normalized median background pixel displacement between adjacent frames."""
    imgs = sorted(p for p in seq_img_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    motion: Dict[int, Optional[float]] = {}
    prev_gray = None
    prev_frame = None
    for img_path in imgs:
        fr = int(img_path.stem)
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            motion[fr] = None
            prev_gray = None
            continue
        if prev_gray is None or prev_frame is None or fr != prev_frame + 1:
            motion[fr] = None
            prev_gray = gray
            prev_frame = fr
            continue
        h, w = gray.shape[:2]
        mask = np.full((h, w), 255, dtype=np.uint8)
        for x1, y1, x2, y2 in fg_boxes_by_frame.get(prev_frame, []):
            mask[max(0, int(y1)) : min(h, int(y2)), max(0, int(x1)) : min(w, int(x2))] = 0
        pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=200, qualityLevel=0.01, minDistance=12, mask=mask)
        if pts is None or len(pts) < 10:
            motion[fr] = None
        else:
            nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None)
            good = (status.reshape(-1) == 1)
            if good.sum() < 8:
                motion[fr] = None
            else:
                disp = np.linalg.norm(nxt[good].reshape(-1, 2) - pts[good].reshape(-1, 2), axis=1)
                diag = float(np.hypot(w, h))
                motion[fr] = float(np.median(disp) / max(diag, 1.0))
        prev_gray = gray
        prev_frame = fr
    return motion


def size_bucket(height_px: float) -> str:
    if height_px < 40.0:
        return "small (<40px)"
    if height_px < 100.0:
        return "medium (40-100px)"
    return "large (>=100px)"


def analyze_sequence_class(
    gt_labels: List[KittiLabel],
    pred_labels: List[KittiLabel],
    cls_name: str,
    iou_thresh: float = 0.5,
) -> Dict:
    gts = [l for l in gt_labels if l.obj_type == cls_name and l.track_id >= 0]
    preds = [l for l in pred_labels if l.obj_type == cls_name]

    gt_by_frame = defaultdict(list)
    for l in gts:
        gt_by_frame[l.frame].append(l)
    pred_by_frame = defaultdict(list)
    for l in preds:
        pred_by_frame[l.frame].append(l)

    # Match GT -> best predicted track ID per frame
    gt_match: Dict[Tuple[int, int], Optional[int]] = {}  # (frame, gt_id) -> pred_id or None
    occ_stats = defaultdict(lambda: {"gt": 0, "matched": 0})
    size_stats = defaultdict(lambda: {"gt": 0, "matched": 0})
    scale_shift_stats = {"stable": {"pairs": 0, "both_matched": 0, "id_kept": 0}, "rapid_shift": {"pairs": 0, "both_matched": 0, "id_kept": 0}}

    for fr, fg_list in gt_by_frame.items():
        pr_list = pred_by_frame.get(fr, [])
        pr_boxes = np.array([p.bbox_xyxy for p in pr_list], dtype=np.float32) if pr_list else np.zeros((0, 4), dtype=np.float32)
        overlaps = iou_matrix(np.array([g.bbox_xyxy for g in fg_list]), pr_boxes)
        pairs, _, _ = linear_assign(1.0 - overlaps, 1.0 - iou_thresh)
        ids = {i: pr_list[j].track_id for i, j in pairs}
        for i, g in enumerate(fg_list):
            matched_pred_id = ids.get(i)
            gt_match[(fr, g.track_id)] = matched_pred_id
            occ_stats[g.occluded]["gt"] += 1
            occ_stats[g.occluded]["matched"] += int(matched_pred_id is not None)
            sb = size_bucket(g.height_2d)
            size_stats[sb]["gt"] += 1
            size_stats[sb]["matched"] += int(matched_pred_id is not None)

    # Track-level reappearance ID recovery after occlusion & rapid scale shifts
    by_gt_id = defaultdict(list)
    for l in gts:
        by_gt_id[l.track_id].append(l)

    # Score the first visible return. A qualifying event must be contiguous:
    # visible -> partial/large occlusion -> visible. Unknown state breaks it.
    reappear_events = reappear_recovered = returned = known_before = 0
    for tid, track in by_gt_id.items():
        ordered = sorted(track, key=lambda g: g.frame)
        before = None
        previous = None
        for g in ordered:
            pid = gt_match[(g.frame, tid)]
            if previous is None or previous.frame + 1 != g.frame:
                before = None
            else:
                previous_id = gt_match[(previous.frame, tid)]
                if previous.height_2d > 0 and g.height_2d > 0:
                    change = abs(np.log(g.height_2d / previous.height_2d))
                    stats = scale_shift_stats["rapid_shift" if change >= 0.08 else "stable"]
                    stats["pairs"] += 1
                    if previous_id is not None and pid is not None:
                        stats["both_matched"] += 1
                        stats["id_kept"] += int(previous_id == pid)
                if g.occluded in (1, 2) and previous.occluded == 0:
                    before = previous
                if g.occluded == 0 and before is not None:
                    initial_id = gt_match[(before.frame, tid)]
                    reappear_events += 1
                    known_before += int(initial_id is not None)
                    returned += int(pid is not None)
                    reappear_recovered += int(initial_id is not None and initial_id == pid)
            if g.occluded not in (1, 2):
                before = None
            previous = g

    return {
        "occlusion_recall": {
            str(k): {**v, "recall": round(v["matched"] / max(1, v["gt"]), 4)}
            for k, v in sorted(occ_stats.items())
        },
        "occlusion_reappearance": {
            "events": reappear_events,
            "matched_on_return": returned,
            "matched_before": known_before,
            "conditional_recovery_rate": reappear_recovered / known_before if known_before else None,
            "recovered": reappear_recovered,
            "recovery_rate": round(reappear_recovered / max(1, reappear_events), 4) if reappear_events else None,
        },
        "size_recall": {
            k: {**v, "recall": round(v["matched"] / max(1, v["gt"]), 4)}
            for k, v in size_stats.items()
        },
        "scale_shift_id_continuity": {
            k: {**v, "conditional_id_kept_rate": v["id_kept"] / v["both_matched"] if v["both_matched"] else None, "id_kept_rate": round(v["id_kept"] / max(1, v["pairs"]), 4) if v["pairs"] else None}
            for k, v in scale_shift_stats.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run robustness analysis on tracking outputs.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--skip-ego-motion", action="store_true")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with Path(cfg["data"]["splits_path"]).open("r", encoding="utf-8") as f:
        split_data = json.load(f)

    seq_ids = split_data["splits"][args.split]
    label_dir = Path(cfg["data"]["label_dir"])
    image_dir = Path(cfg["data"]["image_dir"])
    classes = list(cfg["data"]["target_classes"].keys())

    results: Dict = {"pred_dir": str(args.pred_dir), "split": args.split, "sequences": {}}
    for seq_id in seq_ids:
        gt_lbls = read_kitti_labels(label_dir / f"{seq_id}.txt")
        pred_path = args.pred_dir / f"{seq_id}.txt"
        pred_lbls = read_kitti_labels(pred_path)
        seq_res: Dict = {
            "classes": {cls: analyze_sequence_class(gt_lbls, pred_lbls, cls) for cls in classes}
        }
        if not args.skip_ego_motion and (image_dir / seq_id).is_dir():
            fg_by_frame = defaultdict(list)
            for l in gt_lbls:
                if l.obj_type in classes:
                    fg_by_frame[l.frame].append(l.bbox_xyxy)
            mot = estimate_ego_motion_proxy(image_dir / seq_id, fg_by_frame)
            vals = [v for v in mot.values() if v is not None]
            seq_res["ego_motion_proxy"] = {
                "estimated_frames": len(vals),
                "failed_frames": sum(1 for v in mot.values() if v is None),
                "median_norm_disp": round(float(np.median(vals)), 5) if vals else None,
                "p90_norm_disp": round(float(np.percentile(vals, 90)), 5) if vals else None,
            }
        results["sequences"][seq_id] = seq_res

    out_path = Path(cfg["project"]["root"]) / "outputs" / "matching_corrections" / "eval" / f"robustness_{args.pred_dir.name}_{args.split}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    print(f"Saved robustness analysis to {out_path}")


if __name__ == "__main__":
    main()

