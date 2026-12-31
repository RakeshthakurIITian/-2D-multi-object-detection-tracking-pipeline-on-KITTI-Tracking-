"""Run a detector once per sequence and cache raw detections to JSON.

Keeps low-confidence boxes (default conf=0.05) so that downstream tracking ablations
(high-conf-only vs. full ByteTrack) evaluate on the exact same cached detector outputs.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import torch
import yaml
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache raw detections per KITTI sequence.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--model", type=str, required=True, help="Path to weights (.pt) or yolov8n.pt")
    parser.add_argument("--tag", type=str, required=True, help="Output folder name under outputs/detections/")
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="test")
    parser.add_argument("--conf", type=float, default=None, help="Override inference confidence threshold")
    parser.add_argument("--imgsz", type=int, default=None, help="Override imgsz")
    parser.add_argument("--coco-map", action="store_true", help="Map COCO class IDs (2->Car, 0->Pedestrian)")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    with Path(cfg["data"]["splits_path"]).open("r", encoding="utf-8") as f:
        split_data = json.load(f)

    if args.split == "all":
        seq_ids = sorted(
            split_data["splits"]["train"] + split_data["splits"]["val"] + split_data["splits"]["test"]
        )
    else:
        seq_ids = split_data["splits"][args.split]

    inf_cfg = cfg["detector"]["inference"]
    conf = float(args.conf if args.conf is not None else inf_cfg["conf"])
    iou = float(inf_cfg["iou"])
    max_det = int(inf_cfg["max_det"])
    imgsz = int(args.imgsz if args.imgsz is not None else cfg["detector"]["imgsz"])

    if args.coco_map:
        id_to_class = {int(k): v for k, v in cfg["data"]["coco_to_kitti_class"].items()}
    else:
        id_to_class = {int(v): k for k, v in cfg["data"]["target_classes"].items()}

    image_dir = Path(cfg["data"]["image_dir"])
    out_dir = Path(cfg["project"]["root"]) / "outputs" / "detections" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(args.model)

    total_frames = 0
    total_dets = 0
    t0 = time.perf_counter()

    for seq_id in seq_ids:
        seq_img_dir = image_dir / seq_id
        imgs = sorted(p for p in seq_img_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        seq_frames: Dict[str, List[Dict]] = {}

        for img_path in imgs:
            frame_idx = int(img_path.stem)
            res = model.predict(
                source=str(img_path),
                imgsz=imgsz,
                conf=conf,
                iou=iou,
                max_det=max_det,
                device=device,
                verbose=False,
            )[0]

            dets: List[Dict] = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                for box, score, cls_id in zip(xyxy, confs, clss):
                    if cls_id not in id_to_class:
                        continue
                    dets.append(
                        {
                            "class": id_to_class[cls_id],
                            "score": float(score),
                            "bbox": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                        }
                    )
            seq_frames[str(frame_idx)] = dets
            total_dets += len(dets)
            total_frames += 1

        out_path = out_dir / f"{seq_id}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "seq_id": seq_id,
                    "num_frames": len(imgs),
                    "model": args.model,
                    "imgsz": imgsz,
                    "conf": conf,
                    "iou": iou,
                    "frames": seq_frames,
                },
                f,
            )
        print(f"Cached {seq_id}: {len(imgs)} frames -> {out_path}")

    elapsed = time.perf_counter() - t0
    meta = {
        "tag": args.tag,
        "model": args.model,
        "split": args.split,
        "sequences": seq_ids,
        "total_frames": total_frames,
        "total_detections": total_dets,
        "elapsed_seconds": round(elapsed, 2),
        "fps": round(total_frames / max(elapsed, 1e-6), 2),
    }
    with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Done caching {args.tag}: {total_frames} frames in {elapsed:.1f}s ({meta['fps']} FPS)")


if __name__ == "__main__":
    main()

