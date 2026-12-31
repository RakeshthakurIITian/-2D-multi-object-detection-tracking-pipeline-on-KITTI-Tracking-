"""Real-time 2D detection + ByteTrack (+ optional CMC) on any video file or webcam.

Examples:
  # Play live window on a video file (press 'q' to quit)
  python src/run_video.py --source path/to/video.mp4

  # Run on live webcam (device 0) with camera-motion compensation enabled
  python src/run_video.py --source 0 --cmc

  # Save annotated output video without opening a window
  python src/run_video.py --source path/to/video.mp4 --cmc --save outputs/visuals/demo_out.mp4 --no-show
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict, List, Tuple

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

from track import SingleClassByteTracker, estimate_frame_translation


def id_color(track_id: int) -> Tuple[int, int, int]:
    hue = (int(track_id) * 47) % 180
    hsv = np.uint8([[[hue, 230, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time YOLOv8n + ByteTrack (+CMC) on video or webcam.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--model", type=str, default="outputs/train/kitti_yolov8n/weights/best.pt")
    parser.add_argument("--source", type=str, required=True, help="Video file path, image folder, or webcam index (e.g. 0).")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--high-thresh", type=float, default=0.35, help="Val-tuned default for Car/overall balance.")
    parser.add_argument("--low-thresh", type=float, default=0.05)
    parser.add_argument("--new-track-thresh", type=float, default=0.40)
    parser.add_argument("--cmc", action="store_true", help="Enable foreground-masked optical-flow CMC.")
    parser.add_argument("--trail", type=int, default=20, help="Number of past centers to draw as motion trail.")
    parser.add_argument("--coco-map", action="store_true", help="Map COCO class IDs (2->Car, 0->Pedestrian) when using yolov8n.pt.")
    parser.add_argument("--save", type=Path, default=None, help="Optional output MP4 path.")
    parser.add_argument("--no-show", action="store_true", help="Disable live display window.")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.coco_map:
        id_to_class = {int(k): v for k, v in cfg["data"]["coco_to_kitti_class"].items()}
    else:
        id_to_class = {int(v): k for k, v in cfg["data"]["target_classes"].items()}
    target_classes = list(cfg["data"]["target_classes"].keys())
    trk_cfg = cfg["tracker"]

    trackers = {
        cls_name: SingleClassByteTracker(
            mode="bytetrack",
            high_thresh=args.high_thresh,
            low_thresh=args.low_thresh,
            new_track_thresh=args.new_track_thresh,
            match_thresh=float(trk_cfg["match_thresh"]),
            low_match_thresh=float(trk_cfg["low_match_thresh"]),
            track_buffer=int(trk_cfg["track_buffer"]),
            min_box_area=float(trk_cfg["min_box_area"]),
        )
        for cls_name in target_classes
    }
    id_offset = {cls_name: idx * 100000 for idx, cls_name in enumerate(target_classes)}
    trails: Dict[int, Deque[Tuple[int, int]]] = defaultdict(lambda: deque(maxlen=max(1, args.trail)))

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(args.save), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (width, height))

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(args.model)
    prev_gray = None
    prev_fg_boxes: List[List[float]] = []
    frame_idx = 0
    ema_fps = 0.0

    print(f"Running real-time tracking on '{args.source}' (device={device}, CMC={args.cmc}). Press 'q' to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()

            cmc_shift = None
            if args.cmc:
                curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                cmc_shift = estimate_frame_translation(prev_gray, curr_gray, prev_fg_boxes)
                prev_gray = curr_gray

            res = model.predict(
                source=frame,
                imgsz=args.imgsz,
                conf=args.low_thresh,
                iou=float(cfg["detector"]["inference"]["iou"]),
                max_det=int(cfg["detector"]["inference"]["max_det"]),
                device=device,
                verbose=False,
            )[0]

            dets_by_cls: Dict[str, List[Tuple[np.ndarray, float]]] = {c: [] for c in target_classes}
            next_fg_boxes: List[List[float]] = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                for box, score, cid in zip(xyxy, confs, clss):
                    if cid in id_to_class:
                        cls_name = id_to_class[cid]
                        dets_by_cls[cls_name].append((box, float(score)))
                        if float(score) >= args.high_thresh:
                            next_fg_boxes.append([float(box[0]), float(box[1]), float(box[2]), float(box[3])])
            prev_fg_boxes = next_fg_boxes

            counts = {}
            for cls_name in target_classes:
                items = dets_by_cls[cls_name]
                if items:
                    boxes = np.stack([b for b, _ in items], axis=0).astype(np.float32)
                    scores = np.array([s for _, s in items], dtype=np.float32)
                else:
                    boxes = np.zeros((0, 4), dtype=np.float32)
                    scores = np.zeros((0,), dtype=np.float32)

                tracks = trackers[cls_name].update(boxes, scores, cmc_shift=cmc_shift)
                counts[cls_name] = len(tracks)
                for tid, box, score in tracks:
                    gid = id_offset[cls_name] + tid
                    color = id_color(gid)
                    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    trails[gid].append((cx, cy))
                    if len(trails[gid]) >= 2:
                        pts = np.array(trails[gid], dtype=np.int32).reshape((-1, 1, 2))
                        cv2.polylines(frame, [pts], False, color, 2)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    label = f"{cls_name[:3]}#{tid} {score:.2f}"
                    cv2.putText(frame, label, (x1, max(22, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)

            inst_fps = 1.0 / max(time.perf_counter() - t0, 1e-6)
            ema_fps = inst_fps if ema_fps == 0.0 else (0.9 * ema_fps + 0.1 * inst_fps)
            hud = (
                f"FPS: {ema_fps:4.1f}  |  Frame: {frame_idx:04d}  |  "
                f"Car: {counts.get('Car', 0)}  Ped: {counts.get('Pedestrian', 0)}  |  "
                f"CMC: {'ON' if args.cmc else 'OFF'}"
            )
            cv2.rectangle(frame, (0, 0), (width, 34), (18, 18, 22), -1)
            cv2.putText(frame, hud, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 245), 2, cv2.LINE_AA)

            if writer is not None:
                writer.write(frame)
            if not args.no_show:
                cv2.imshow("KITTI YOLOv8n + ByteTrack (press q to quit)", frame)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()
    print(f"Done: processed {frame_idx} frames (avg ~{ema_fps:.1f} FPS)." + (f" Saved to {args.save}" if args.save else ""))


if __name__ == "__main__":
    main()

