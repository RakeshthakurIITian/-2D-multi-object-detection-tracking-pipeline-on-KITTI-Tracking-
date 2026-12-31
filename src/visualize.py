"""Render side-by-side comparison videos and keyframe montages for KITTI tracking runs.

Example:
  python src/visualize.py --seq 0016 --left outputs/tracks/finetuned_high_conf --right outputs/tracks/finetuned_bytetrack --left-label "High-Conf Only" --right-label "ByteTrack"
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import yaml

from kitti_io import KittiLabel, read_kitti_labels


def id_color(track_id: int) -> Tuple[int, int, int]:
    """Deterministic bright BGR color per track ID."""
    hue = (int(track_id) * 47) % 180
    hsv = np.uint8([[[hue, 230, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def draw_tracks(img: np.ndarray, labels: List[KittiLabel], title: str) -> np.ndarray:
    canvas = img.copy()
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 32), (18, 18, 22), -1)
    cv2.putText(
        canvas,
        f"{title}  |  boxes={len(labels)}",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (240, 240, 245),
        2,
        cv2.LINE_AA,
    )
    for lbl in labels:
        color = id_color(lbl.track_id)
        x1, y1, x2, y2 = int(lbl.left), int(lbl.top), int(lbl.right), int(lbl.bottom)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        short_id = lbl.track_id % 100000
        prefix = "C" if lbl.obj_type == "Car" else "P"
        tag = f"{prefix}{short_id}"
        cv2.putText(
            canvas,
            tag,
            (x1, max(44, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas


def load_by_frame(track_file: Path) -> Dict[int, List[KittiLabel]]:
    by_fr: Dict[int, List[KittiLabel]] = defaultdict(list)
    if track_file.is_file():
        for l in read_kitti_labels(track_file):
            by_fr[l.frame].append(l)
    return by_fr


def render_comparison(
    image_dir: Path,
    seq_id: str,
    left_dir: Path,
    right_dir: Path,
    left_label: str,
    right_label: str,
    out_video: Path,
    out_montage: Path,
    fps: int = 10,
) -> None:
    seq_img_dir = image_dir / seq_id
    imgs = sorted(p for p in seq_img_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not imgs:
        raise FileNotFoundError(f"No images in {seq_img_dir}")

    left_by_fr = load_by_frame(left_dir / f"{seq_id}.txt")
    right_by_fr = load_by_frame(right_dir / f"{seq_id}.txt")

    sample = cv2.imread(str(imgs[0]))
    h, w = sample.shape[:2]
    # Stack vertically so full 1242px width stays readable at 1:1 horizontal detail
    out_w, out_h = w, h * 2 + 6
    out_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))

    # Pick 3 informative frames where right has strictly more tracked boxes than left (or evenly spaced)
    diffs = []
    for p in imgs:
        fr = int(p.stem)
        diffs.append((len(right_by_fr.get(fr, [])) - len(left_by_fr.get(fr, [])), fr, p))
    best_frames = sorted(diffs, key=lambda x: (x[0], -abs(x[1] - len(imgs) // 2)), reverse=True)
    picked: List[Tuple[int, Path]] = []
    for _, fr, p in best_frames:
        if all(abs(fr - pfr) >= 18 for pfr, _ in picked):
            picked.append((fr, p))
        if len(picked) >= 3:
            break
    picked = sorted(picked, key=lambda x: x[0])
    montage_rows: List[np.ndarray] = []
    picked_set = {fr for fr, _ in picked}

    divider = np.full((6, w, 3), 240, dtype=np.uint8)
    for img_path in imgs:
        fr = int(img_path.stem)
        img = cv2.imread(str(img_path))
        top = draw_tracks(img, left_by_fr.get(fr, []), f"Seq {seq_id} | Frame {fr:04d} | {left_label}")
        bot = draw_tracks(img, right_by_fr.get(fr, []), f"Seq {seq_id} | Frame {fr:04d} | {right_label}")
        stacked = np.vstack([top, divider, bot])
        writer.write(stacked)
        if fr in picked_set:
            montage_rows.append(stacked)

    writer.release()
    if montage_rows:
        sep = np.full((12, w, 3), 30, dtype=np.uint8)
        canvas = montage_rows[0]
        for row in montage_rows[1:]:
            canvas = np.vstack([canvas, sep, row])
        out_montage.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_montage), canvas)

    print(f"Wrote video:   {out_video} ({len(imgs)} frames @ {fps} FPS)")
    print(f"Wrote montage: {out_montage} (frames {[fr for fr, _ in picked]})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render side-by-side tracking comparison video & montage.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--seq", type=str, required=True)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--left-label", type=str, default="High-Conf Only")
    parser.add_argument("--right-label", type=str, default="ByteTrack")
    parser.add_argument("--out-video", type=Path, default=None)
    parser.add_argument("--out-montage", type=Path, default=None)
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    image_dir = Path(cfg["data"]["image_dir"])
    vis_dir = Path(cfg["project"]["root"]) / "outputs" / "visuals"
    tag = f"{args.seq}_{args.left.name}_vs_{args.right.name}"
    out_video = args.out_video or (vis_dir / f"{tag}.mp4")
    out_montage = args.out_montage or (vis_dir / f"{tag}_montage.png")

    render_comparison(
        image_dir,
        args.seq,
        args.left,
        args.right,
        args.left_label,
        args.right_label,
        out_video,
        out_montage,
        fps=args.fps,
    )


if __name__ == "__main__":
    main()

