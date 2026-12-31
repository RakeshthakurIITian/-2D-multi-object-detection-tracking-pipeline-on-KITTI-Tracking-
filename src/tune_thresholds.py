"""Sweep ByteTrack thresholds on the validation split and save the best frozen config.

Optimizes mean HOTA across Car and Pedestrian on `val` (0002, 0011, 0015, 0017)
without touching the held-out `test` split.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Dict, List

import yaml

from evaluate_tracking import run_trackeval
from kitti_io import write_kitti_labels
from track import track_sequence


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune ByteTrack thresholds on KITTI val split.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--det-dir", type=Path, default=Path("outputs/detections/finetuned_val"))
    parser.add_argument("--out-json", type=Path, default=Path("outputs/eval/val_threshold_tuning.json"))
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with Path(cfg["data"]["splits_path"]).open("r", encoding="utf-8") as f:
        split_data = json.load(f)

    val_seqs = split_data["splits"]["val"]
    classes = list(cfg["data"]["target_classes"].keys())
    gt_dir = Path(cfg["data"]["label_dir"])
    image_dir = Path(cfg["data"]["image_dir"])
    base_trk = dict(cfg["tracker"])

    # Focused grid around conservative default high_thresh=0.5
    candidates: List[Dict] = []
    for high_t in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
        for low_t in (0.05, 0.10):
            if low_t >= high_t:
                continue
            cand = dict(base_trk)
            cand["high_thresh"] = high_t
            cand["new_track_thresh"] = round(min(high_t + 0.05, 0.90), 2)
            cand["low_thresh"] = low_t
            candidates.append(cand)

    results: List[Dict] = []
    best_entry = None
    best_score = -1.0

    with tempfile.TemporaryDirectory(prefix="kitti_tune_") as tmp:
        tmp_root = Path(tmp)
        for idx, trk_cfg in enumerate(candidates, 1):
            pred_dir = tmp_root / f"cand_{idx:02d}"
            eval_dir = tmp_root / f"eval_{idx:02d}"
            for sid in val_seqs:
                labels = track_sequence(args.det_dir / f"{sid}.json", "bytetrack", trk_cfg, classes)
                write_kitti_labels(pred_dir / f"{sid}.txt", labels, include_score=True)

            ev = run_trackeval(gt_dir, pred_dir, image_dir, val_seqs, classes, eval_dir)
            car = ev["Car"]["combined"]
            ped = ev["Pedestrian"]["combined"]
            mean_hota = 0.5 * (car["HOTA"] + ped["HOTA"])
            entry = {
                "high_thresh": trk_cfg["high_thresh"],
                "new_track_thresh": trk_cfg["new_track_thresh"],
                "low_thresh": trk_cfg["low_thresh"],
                "mean_HOTA": round(mean_hota, 3),
                "Car": car,
                "Pedestrian": ped,
                "tracker_config": trk_cfg,
            }
            results.append(entry)
            print(
                f"[{idx:02d}/{len(candidates)}] high={trk_cfg['high_thresh']:.2f} "
                f"new={trk_cfg['new_track_thresh']:.2f} low={trk_cfg['low_thresh']:.2f} | "
                f"mean_HOTA={mean_hota:.3f} (Car={car['HOTA']:.3f}, Ped={ped['HOTA']:.3f})"
            )
            if mean_hota > best_score:
                best_score = mean_hota
                best_entry = entry

    results_sorted = sorted(results, key=lambda r: r["mean_HOTA"], reverse=True)
    payload = {
        "split": "val",
        "sequences": val_seqs,
        "det_dir": str(args.det_dir),
        "best": best_entry,
        "all_results": results_sorted,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with args.out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n=== Best val config ===")
    print(json.dumps(best_entry, indent=2))
    print(f"Saved tuning report to {args.out_json}")


if __name__ == "__main__":
    main()

