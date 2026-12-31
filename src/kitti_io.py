"""Utilities for reading and writing raw KITTI Tracking 2D label_02 files.

KITTI Tracking label_02 format (space-separated, 17 columns for GT, 18 with score for predictions):
  0  frame        int     Frame number (0-indexed)
  1  track_id     int     Unique object id (-1 for DontCare)
  2  type         str     Car, Van, Truck, Pedestrian, Person_sitting, Cyclist, Tram, Misc, DontCare
  3  truncated    float   [0..1]
  4  occluded     int     0=visible, 1=partly occluded, 2=largely occluded, 3=unknown
  5  alpha        float   Observation angle [-pi..pi]
  6  left         float   2D bbox left (x1, pixels)
  7  top          float   2D bbox top (y1, pixels)
  8  right        float   2D bbox right (x2, pixels)
  9  bottom       float   2D bbox bottom (y2, pixels)
  10 height       float   3D object height
  11 width        float   3D object width
  12 length       float   3D object length
  13 x            float   3D location x
  14 y            float   3D location y
  15 z            float   3D location z
  16 rotation_y   float   3D rotation around Y-axis
  17 score        float   Confidence score (optional; predictions only)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional


@dataclass
class KittiLabel:
    frame: int
    track_id: int
    obj_type: str
    truncated: float
    occluded: int
    alpha: float
    left: float
    top: float
    right: float
    bottom: float
    height_3d: float = -1.0
    width_3d: float = -1.0
    length_3d: float = -1.0
    loc_x: float = -1000.0
    loc_y: float = -1000.0
    loc_z: float = -1000.0
    rotation_y: float = -10.0
    score: Optional[float] = None

    @property
    def width_2d(self) -> float:
        return max(0.0, self.right - self.left)

    @property
    def height_2d(self) -> float:
        return max(0.0, self.bottom - self.top)

    @property
    def bbox_xyxy(self) -> tuple[float, float, float, float]:
        return (self.left, self.top, self.right, self.bottom)

    def to_kitti_line(self, include_score: bool = True) -> str:
        fields = [
            f"{self.frame}",
            f"{self.track_id}",
            self.obj_type,
            f"{self.truncated:.6f}",
            f"{self.occluded}",
            f"{self.alpha:.6f}",
            f"{self.left:.6f}",
            f"{self.top:.6f}",
            f"{self.right:.6f}",
            f"{self.bottom:.6f}",
            f"{self.height_3d:.6f}",
            f"{self.width_3d:.6f}",
            f"{self.length_3d:.6f}",
            f"{self.loc_x:.6f}",
            f"{self.loc_y:.6f}",
            f"{self.loc_z:.6f}",
            f"{self.rotation_y:.6f}",
        ]
        if include_score:
            score_val = 1.0 if self.score is None else self.score
            fields.append(f"{score_val:.6f}")
        return " ".join(fields)


def read_kitti_labels(path: Path) -> List[KittiLabel]:
    labels: List[KittiLabel] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            score = float(parts[17]) if len(parts) >= 18 else None
            labels.append(
                KittiLabel(
                    frame=int(parts[0]),
                    track_id=int(parts[1]),
                    obj_type=parts[2],
                    truncated=float(parts[3]),
                    occluded=int(float(parts[4])),
                    alpha=float(parts[5]),
                    left=float(parts[6]),
                    top=float(parts[7]),
                    right=float(parts[8]),
                    bottom=float(parts[9]),
                    height_3d=float(parts[10]),
                    width_3d=float(parts[11]),
                    length_3d=float(parts[12]),
                    loc_x=float(parts[13]),
                    loc_y=float(parts[14]),
                    loc_z=float(parts[15]),
                    rotation_y=float(parts[16]),
                    score=score,
                )
            )
    return labels


def write_kitti_labels(path: Path, labels: Iterable[KittiLabel], include_score: bool = True) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sorted_labels = sorted(labels, key=lambda x: (x.frame, x.track_id, x.obj_type))
    with path.open("w", encoding="utf-8") as f:
        for lbl in sorted_labels:
            f.write(lbl.to_kitti_line(include_score=include_score) + "\n")


def infer_num_frames(seq_id: str, image_dir: Path, label_path: Optional[Path] = None) -> int:
    seq_img_dir = Path(image_dir) / seq_id
    if seq_img_dir.is_dir():
        imgs = sorted(p for p in seq_img_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if imgs:
            return len(imgs)
    if label_path is not None and Path(label_path).is_file():
        labels = read_kitti_labels(Path(label_path))
        if labels:
            return max(lbl.frame for lbl in labels) + 1
    return 0

