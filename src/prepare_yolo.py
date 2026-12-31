"""Convert KITTI Tracking image_02 + label_02 into YOLO format using frozen splits.

Keeps raw label_02 files completely untouched for TrackEval evaluation.
Uses hardlinks where possible to avoid duplicating 15 GB of PNG images.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import cv2
import yaml

from kitti_io import read_kitti_labels


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        try:
            os.symlink(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def prepare_split(
    split_name: str,
    seq_ids: List[str],
    image_dir: Path,
    label_dir: Path,
    yolo_dir: Path,
    target_classes: Dict[str, int],
) -> Dict[str, int]:
    out_img_dir = yolo_dir / "images" / split_name
    out_lbl_dir = yolo_dir / "labels" / split_name
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    stats = {"images": 0, "empty_images": 0, "boxes": 0, "car_boxes": 0, "ped_boxes": 0}
    for seq_id in seq_ids:
        seq_img_dir = image_dir / seq_id
        if not seq_img_dir.is_dir():
            raise FileNotFoundError(f"Missing image sequence directory: {seq_img_dir}")
        lbl_path = label_dir / f"{seq_id}.txt"
        labels = read_kitti_labels(lbl_path)
        by_frame = defaultdict(list)
        for lbl in labels:
            if lbl.obj_type in target_classes:
                by_frame[lbl.frame].append(lbl)

        imgs = sorted(p for p in seq_img_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if not imgs:
            raise FileNotFoundError(f"No images found in {seq_img_dir}")

        # KITTI sequences have constant image dimensions within a drive
        sample_img = cv2.imread(str(imgs[0]))
        if sample_img is None:
            raise RuntimeError(f"Failed to read image: {imgs[0]}")
        img_h, img_w = sample_img.shape[:2]

        for img_path in imgs:
            frame_idx = int(img_path.stem)
            out_stem = f"{seq_id}_{img_path.stem}"
            link_or_copy(img_path, out_img_dir / f"{out_stem}{img_path.suffix}")
            out_lbl = out_lbl_dir / f"{out_stem}.txt"

            frame_labels = by_frame.get(frame_idx, [])
            lines: List[str] = []
            for lbl in frame_labels:
                cls_id = target_classes[lbl.obj_type]
                x1 = max(0.0, min(float(img_w), lbl.left))
                y1 = max(0.0, min(float(img_h), lbl.top))
                x2 = max(0.0, min(float(img_w), lbl.right))
                y2 = max(0.0, min(float(img_h), lbl.bottom))
                bw = x2 - x1
                bh = y2 - y1
                if bw <= 1.0 or bh <= 1.0:
                    continue
                cx = (x1 + x2) / (2.0 * img_w)
                cy = (y1 + y2) / (2.0 * img_h)
                wn = bw / img_w
                hn = bh / img_h
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {wn:.6f} {hn:.6f}")
                stats["boxes"] += 1
                if lbl.obj_type == "Car":
                    stats["car_boxes"] += 1
                elif lbl.obj_type == "Pedestrian":
                    stats["ped_boxes"] += 1

            with out_lbl.open("w", encoding="utf-8") as f:
                if lines:
                    f.write("\n".join(lines) + "\n")
            stats["images"] += 1
            if not lines:
                stats["empty_images"] += 1
    return stats


def write_dataset_yaml(yolo_dir: Path, target_classes: Dict[str, int]) -> Path:
    names = {int(v): k for k, v in target_classes.items()}
    data_yaml = {
        "path": str(yolo_dir.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": names,
    }
    out_path = yolo_dir / "data.yaml"
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare YOLO dataset from frozen KITTI splits.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    splits_path = Path(cfg["data"]["splits_path"])
    with splits_path.open("r", encoding="utf-8") as f:
        split_data = json.load(f)

    image_dir = Path(cfg["data"]["image_dir"])
    label_dir = Path(cfg["data"]["label_dir"])
    yolo_dir = Path(cfg["data"]["yolo_dir"])
    target_classes = {k: int(v) for k, v in cfg["data"]["target_classes"].items()}

    yolo_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "val", "test"):
        seq_ids = split_data["splits"][split_name]
        stats = prepare_split(split_name, seq_ids, image_dir, label_dir, yolo_dir, target_classes)
        print(f"{split_name.upper():5s}: {stats}")

    data_yaml = write_dataset_yaml(yolo_dir, target_classes)
    print(f"Wrote YOLO dataset YAML to {data_yaml}")


if __name__ == "__main__":
    main()

