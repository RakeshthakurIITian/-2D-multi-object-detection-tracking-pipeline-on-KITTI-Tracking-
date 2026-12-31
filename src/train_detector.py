"""Train / fine-tune YOLOv8n on KITTI Tracking (Car, Pedestrian).

Use --pilot to run a 1-epoch timing and VRAM benchmark before committing to the full run.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8n on KITTI 2D Tracking.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--pilot", action="store_true", help="Run a 1-epoch timing & VRAM pilot.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs from config.")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size from config.")
    parser.add_argument("--imgsz", type=int, default=None, help="Override imgsz from config.")
    parser.add_argument("--name", type=str, default=None, help="Run name under outputs/train.")
    parser.add_argument("--resume", action="store_true", help="Resume training from last.pt of the run.")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    det = cfg["detector"]
    aug = det["augmentation"]
    yolo_yaml = Path(cfg["data"]["yolo_dir"]) / "data.yaml"
    if not yolo_yaml.is_file():
        raise FileNotFoundError(f"Missing YOLO data.yaml at {yolo_yaml}. Run prepare_yolo.py first.")

    epochs = int(args.epochs if args.epochs is not None else (det["pilot_epochs"] if args.pilot else det["epochs"]))
    batch = int(args.batch if args.batch is not None else det["batch_size"])
    imgsz = int(args.imgsz if args.imgsz is not None else det["imgsz"])
    run_name = args.name or ("pilot_yolov8n" if args.pilot else "kitti_yolov8n")

    device = 0 if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        gpu_name = torch.cuda.get_device_name(0)
        total_vram_mb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
    else:
        gpu_name = "cpu"
        total_vram_mb = 0.0

    last_ckpt = Path(cfg["project"]["root"]) / "outputs" / "train" / run_name / "weights" / "last.pt"
    if args.resume:
        if not last_ckpt.is_file():
            raise FileNotFoundError(f"No checkpoint found to resume from: {last_ckpt}")
        print(f"Resuming training from {last_ckpt}")
        model = YOLO(str(last_ckpt))
        t0 = time.perf_counter()
        results = model.train(resume=True)
    else:
        print(
            f"Starting {'PILOT' if args.pilot else 'FULL'} training: model={det['model_name']}, "
            f"epochs={epochs}, batch={batch}, imgsz={imgsz}, amp={det['amp']}, device={gpu_name}"
        )

        model = YOLO(det["model_name"])
        t0 = time.perf_counter()
        results = model.train(
            data=str(yolo_yaml),
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            device=device,
            amp=bool(det["amp"]) if device != "cpu" else False,
            workers=int(det["workers"]),
            seed=int(cfg["project"]["seed"]),
            project=str(Path(cfg["project"]["root"]) / "outputs" / "train"),
            name=run_name,
            exist_ok=True,
            optimizer=str(det["optimizer"]),
            lr0=float(det["lr0"]),
            lrf=float(det["lrf"]),
            weight_decay=float(det["weight_decay"]),
            patience=int(det["patience"]),
            fliplr=float(aug["fliplr"]),
            flipud=float(aug["flipud"]),
            mosaic=float(aug["mosaic"]),
            mixup=float(aug["mixup"]),
            copy_paste=float(aug["copy_paste"]),
            scale=float(aug["scale"]),
            translate=float(aug["translate"]),
            degrees=float(aug["degrees"]),
            hsv_h=float(aug["hsv_h"]),
            hsv_s=float(aug["hsv_s"]),
            hsv_v=float(aug["hsv_v"]),
            plots=True,
            save=True,
            verbose=True,
        )
    elapsed_s = time.perf_counter() - t0
    peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
    per_epoch_s = elapsed_s / max(1, epochs)
    est_full_min = (per_epoch_s * int(det["epochs"])) / 60.0

    summary = {
        "mode": "pilot" if args.pilot else "full",
        "run_name": run_name,
        "gpu": gpu_name,
        "total_vram_mb": round(total_vram_mb, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "epochs_run": epochs,
        "batch_size": batch,
        "imgsz": imgsz,
        "elapsed_seconds": round(elapsed_s, 2),
        "seconds_per_epoch": round(per_epoch_s, 2),
        "projected_full_run_epochs": int(det["epochs"]),
        "projected_full_run_minutes": round(est_full_min, 2),
        "save_dir": str(getattr(results, "save_dir", "")),
        "metrics": {
            k: round(float(v), 5)
            for k, v in getattr(results, "results_dict", {}).items()
            if isinstance(v, (int, float))
        },
    }

    report_name = "pilot_report.json" if args.pilot else f"{run_name}_report.json"
    out_path = Path(cfg["project"]["root"]) / "outputs" / report_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Training Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved report to {out_path}")


if __name__ == "__main__":
    main()

