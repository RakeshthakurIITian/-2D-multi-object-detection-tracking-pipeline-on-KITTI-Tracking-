"""Per-class 2D Multi-Object Tracker: high-confidence-only ablation vs. full ByteTrack.

Both modes share the exact same Kalman filter, cost metric, initialization threshold,
and track buffer so the only experimental difference between `high_conf` and `bytetrack`
is ByteTrack's second-stage association with low-confidence detections.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from scipy.optimize import linear_sum_assignment

from kitti_io import KittiLabel, write_kitti_labels


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0).astype(np.float32)


def xyxy_to_xyah(bbox: np.ndarray) -> np.ndarray:
    w = max(1.0, float(bbox[2] - bbox[0]))
    h = max(1.0, float(bbox[3] - bbox[1]))
    cx = float(bbox[0]) + w * 0.5
    cy = float(bbox[1]) + h * 0.5
    return np.array([cx, cy, w / h, h], dtype=np.float64)


def xyah_to_xyxy(xyah: np.ndarray) -> np.ndarray:
    cx, cy, a, h = float(xyah[0]), float(xyah[1]), float(xyah[2]), max(1.0, float(xyah[3]))
    w = max(1.0, a * h)
    return np.array([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], dtype=np.float32)


class KalmanBoxFilter:
    """8-state constant-velocity Kalman filter on [cx, cy, a, h, vx, vy, va, vh]."""

    def __init__(self, bbox_xyxy: np.ndarray) -> None:
        self.F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.H = np.eye(4, 8, dtype=np.float64)
        self.x = np.zeros(8, dtype=np.float64)
        self.x[:4] = xyxy_to_xyah(bbox_xyxy)
        self.P = np.diag([10.0, 10.0, 1e-2, 10.0, 1e4, 1e4, 1e-2, 1e4]).astype(np.float64)
        self.Q = np.diag([1.0, 1.0, 1e-3, 1.0, 0.05, 0.05, 1e-4, 0.05]).astype(np.float64)
        self.R = np.diag([1.0, 1.0, 1e-2, 1.0]).astype(np.float64)

    def predict(self) -> np.ndarray:
        # Prevent negative height during long coasts
        if self.x[3] + self.x[7] <= 1.0:
            self.x[7] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return xyah_to_xyxy(self.x[:4])

    def apply_translation(self, dx: float, dy: float) -> None:
        """Shift track center by estimated background camera-motion displacement."""
        self.x[0] += float(dx)
        self.x[1] += float(dy)

    def update(self, bbox_xyxy: np.ndarray) -> np.ndarray:
        z = xyxy_to_xyah(bbox_xyxy)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(8, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P
        return xyah_to_xyxy(self.x[:4])

    @property
    def bbox_xyxy(self) -> np.ndarray:
        return xyah_to_xyxy(self.x[:4])


@dataclass
class Track:
    track_id: int
    kf: KalmanBoxFilter
    score: float
    age: int = 1
    hits: int = 1
    time_since_update: int = 0
    is_active: bool = True


def linear_assign(cost_matrix: np.ndarray, cost_thresh: float) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))
    # A rectangular assignment always selects min(rows, cols) edges.
    # Give each infeasible edge a cost above the sum of all feasible costs:
    # minimizing then maximizes feasible pair count before minimizing distance.
    feasible = np.isfinite(cost_matrix) & (cost_matrix <= cost_thresh)
    costs = np.full(cost_matrix.shape, min(n_rows, n_cols) + 1.0)
    if np.any(feasible):
        values = cost_matrix[feasible].astype(float)
        costs[feasible] = (values - values.min()) / max(1.0, float(np.ptp(values)))
    row_ind, col_ind = linear_sum_assignment(costs)
    matches: List[Tuple[int, int]] = []
    unmatched_rows = set(range(n_rows))
    unmatched_cols = set(range(n_cols))
    for r, c in zip(row_ind, col_ind):
        if feasible[r, c]:
            matches.append((int(r), int(c)))
            unmatched_rows.discard(int(r))
            unmatched_cols.discard(int(c))
    return matches, sorted(unmatched_rows), sorted(unmatched_cols)


class SingleClassByteTracker:
    def __init__(
        self,
        mode: str = "bytetrack",
        high_thresh: float = 0.5,
        low_thresh: float = 0.1,
        new_track_thresh: float = 0.55,
        match_thresh: float = 0.8,
        low_match_thresh: float = 0.5,
        track_buffer: int = 30,
        min_box_area: float = 10.0,
    ) -> None:
        if mode not in {"high_conf", "bytetrack"}:
            raise ValueError(f"Unsupported tracker mode: {mode}")
        self.mode = mode
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.new_track_thresh = new_track_thresh
        self.match_thresh = match_thresh
        self.low_match_thresh = low_match_thresh
        self.track_buffer = track_buffer
        self.min_box_area = min_box_area
        self.tracks: List[Track] = []
        self._next_id = 1

    def _create_track(self, bbox: np.ndarray, score: float) -> Track:
        tid = self._next_id
        self._next_id += 1
        return Track(track_id=tid, kf=KalmanBoxFilter(bbox), score=score)

    def update(
        self,
        boxes_xyxy: np.ndarray,
        scores: np.ndarray,
        cmc_shift: Optional[Tuple[float, float]] = None,
    ) -> List[Tuple[int, np.ndarray, float]]:
        # 1. Predict all existing tracks forward (optionally shift by estimated ego-motion)
        for tr in self.tracks:
            tr.kf.predict()
            if cmc_shift is not None:
                tr.kf.apply_translation(cmc_shift[0], cmc_shift[1])
            tr.age += 1
            tr.time_since_update += 1

        # 2. Split detections into high-conf and low-conf
        high_mask = scores >= self.high_thresh
        low_mask = (scores >= self.low_thresh) & (~high_mask)
        high_boxes, high_scores = boxes_xyxy[high_mask], scores[high_mask]
        low_boxes, low_scores = boxes_xyxy[low_mask], scores[low_mask]

        # 3. Stage 1: match all active tracks against high-confidence detections
        track_boxes = (
            np.stack([tr.kf.bbox_xyxy for tr in self.tracks], axis=0)
            if self.tracks
            else np.zeros((0, 4), dtype=np.float32)
        )
        cost_high = 1.0 - iou_matrix(track_boxes, high_boxes)
        matches_1, unmatched_tr_1, unmatched_det_high = linear_assign(cost_high, self.match_thresh)
        for tr_i, det_i in matches_1:
            tr = self.tracks[tr_i]
            tr.kf.update(high_boxes[det_i])
            tr.score = float(high_scores[det_i])
            tr.hits += 1
            tr.time_since_update = 0

        # 4. Stage 2 (ByteTrack only): match remaining unmatched tracks against low-conf detections
        if self.mode == "bytetrack" and unmatched_tr_1 and len(low_boxes) > 0:
            rem_track_boxes = np.stack([self.tracks[i].kf.bbox_xyxy for i in unmatched_tr_1], axis=0)
            cost_low = 1.0 - iou_matrix(rem_track_boxes, low_boxes)
            matches_2, unmatched_tr_2_rel, _ = linear_assign(cost_low, self.low_match_thresh)
            for rel_i, det_i in matches_2:
                tr = self.tracks[unmatched_tr_1[rel_i]]
                tr.kf.update(low_boxes[det_i])
                tr.score = float(low_scores[det_i])
                tr.hits += 1
                tr.time_since_update = 0
            still_unmatched = [unmatched_tr_1[i] for i in unmatched_tr_2_rel]
        else:
            still_unmatched = unmatched_tr_1

        # 5. Initialize new tracks only from unmatched high-conf detections >= new_track_thresh
        for det_i in unmatched_det_high:
            if float(high_scores[det_i]) >= self.new_track_thresh:
                box = high_boxes[det_i]
                area = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
                if area >= self.min_box_area:
                    self.tracks.append(self._create_track(box, float(high_scores[det_i])))

        # 6. Prune stale tracks
        self.tracks = [tr for tr in self.tracks if tr.time_since_update <= self.track_buffer]

        # 7. Output tracks updated on this frame
        outputs: List[Tuple[int, np.ndarray, float]] = []
        for tr in self.tracks:
            if tr.time_since_update == 0:
                box = tr.kf.bbox_xyxy
                area = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
                if area >= self.min_box_area:
                    outputs.append((tr.track_id, box, tr.score))
        return outputs


def estimate_frame_translation(
    prev_gray: Optional[np.ndarray],
    curr_gray: Optional[np.ndarray],
    fg_boxes: List[List[float]],
) -> Optional[Tuple[float, float]]:
    """Estimate background median (dx, dy) displacement excluding foreground detection boxes."""
    if prev_gray is None or curr_gray is None:
        return None
    h, w = prev_gray.shape[:2]
    mask = np.full((h, w), 255, dtype=np.uint8)
    for b in fg_boxes:
        x1, y1, x2, y2 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
        mask[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = 0
    pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=200, qualityLevel=0.01, minDistance=12, mask=mask)
    if pts is None or len(pts) < 10:
        return None
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts, None)
    good = status.reshape(-1) == 1
    if good.sum() < 8:
        return None
    flow = nxt[good].reshape(-1, 2) - pts[good].reshape(-1, 2)
    dx = float(np.median(flow[:, 0]))
    dy = float(np.median(flow[:, 1]))
    return (dx, dy)


def track_sequence(
    det_json: Path,
    mode: str,
    trk_cfg: Dict,
    target_classes: List[str],
    image_seq_dir: Optional[Path] = None,
    use_cmc: bool = False,
) -> List[KittiLabel]:
    with det_json.open("r", encoding="utf-8") as f:
        data = json.load(f)

    num_frames = int(data["num_frames"])
    frames = data["frames"]
    trackers = {
        cls_name: SingleClassByteTracker(
            mode=mode,
            high_thresh=float(trk_cfg["high_thresh"]),
            low_thresh=float(trk_cfg["low_thresh"]),
            new_track_thresh=float(trk_cfg["new_track_thresh"]),
            match_thresh=float(trk_cfg["match_thresh"]),
            low_match_thresh=float(trk_cfg["low_match_thresh"]),
            track_buffer=int(trk_cfg["track_buffer"]),
            min_box_area=float(trk_cfg["min_box_area"]),
        )
        for cls_name in target_classes
    }

    # Global non-overlapping track IDs across classes for KITTI format cleanliness
    id_offset = {cls_name: idx * 100000 for idx, cls_name in enumerate(target_classes)}
    labels: List[KittiLabel] = []
    prev_gray: Optional[np.ndarray] = None
    prev_fg_boxes: List[List[float]] = []

    for frame_idx in range(num_frames):
        frame_dets = frames.get(str(frame_idx), [])
        cmc_shift: Optional[Tuple[float, float]] = None
        if use_cmc and image_seq_dir is not None:
            img_path = image_seq_dir / f"{frame_idx:06d}.png"
            curr_gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE) if img_path.is_file() else None
            cmc_shift = estimate_frame_translation(prev_gray, curr_gray, prev_fg_boxes)
            prev_gray = curr_gray
            prev_fg_boxes = [d["bbox"] for d in frame_dets if float(d["score"]) >= float(trk_cfg["high_thresh"])]

        for cls_name in target_classes:
            cls_dets = [d for d in frame_dets if d["class"] == cls_name]
            if cls_dets:
                boxes = np.array([d["bbox"] for d in cls_dets], dtype=np.float32)
                scores = np.array([d["score"] for d in cls_dets], dtype=np.float32)
            else:
                boxes = np.zeros((0, 4), dtype=np.float32)
                scores = np.zeros((0,), dtype=np.float32)

            outputs = trackers[cls_name].update(boxes, scores, cmc_shift=cmc_shift)
            for tid, box, score in outputs:
                labels.append(
                    KittiLabel(
                        frame=frame_idx,
                        track_id=id_offset[cls_name] + tid,
                        obj_type=cls_name,
                        truncated=-1.0,
                        occluded=-1,
                        alpha=-10.0,
                        left=float(box[0]),
                        top=float(box[1]),
                        right=float(box[2]),
                        bottom=float(box[3]),
                        score=float(score),
                    )
                )
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Run per-class tracker on cached detections.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--det-dir", type=Path, required=True, help="Directory with cached <seq_id>.json")
    parser.add_argument("--mode", choices=["high_conf", "bytetrack"], required=True)
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="test")
    parser.add_argument("--cmc", action="store_true", help="Enable foreground-masked optical-flow camera-motion compensation.")
    parser.add_argument("--tracker-override", type=Path, default=None, help="JSON file containing tracker_config override (e.g., from val tuning).")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with Path(cfg["data"]["splits_path"]).open("r", encoding="utf-8") as f:
        split_data = json.load(f)

    trk_cfg = dict(cfg["tracker"])
    if args.tracker_override is not None:
        with args.tracker_override.open("r", encoding="utf-8") as f:
            ov = json.load(f)
        trk_cfg.update(ov.get("best", ov).get("tracker_config", ov))

    if args.split == "all":
        seq_ids = sorted(
            split_data["splits"]["train"] + split_data["splits"]["val"] + split_data["splits"]["test"]
        )
    else:
        seq_ids = split_data["splits"][args.split]

    tag = f"constrained_{args.det_dir.name}_{args.mode}" + ("_cmc" if args.cmc else "")
    out_dir = args.out_dir or (Path(cfg["project"]["root"]) / "outputs" / "tracks" / tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_classes = list(cfg["data"]["target_classes"].keys())
    image_dir = Path(cfg["data"]["image_dir"])

    for seq_id in seq_ids:
        det_json = args.det_dir / f"{seq_id}.json"
        if not det_json.is_file():
            raise FileNotFoundError(f"Missing detection cache: {det_json}")
        labels = track_sequence(
            det_json,
            args.mode,
            trk_cfg,
            target_classes,
            image_seq_dir=image_dir / seq_id if args.cmc else None,
            use_cmc=args.cmc,
        )
        out_path = out_dir / f"{seq_id}.txt"
        write_kitti_labels(out_path, labels, include_score=True)
        print(f"Tracked {seq_id} ({args.mode}{', CMC' if args.cmc else ''}): {len(labels)} track boxes -> {out_path}")

    with (out_dir / "tracker_config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "mode": args.mode,
                "assignment": "maximum feasible cardinality then minimum cost",
                "cmc": bool(args.cmc),
                "det_dir": str(args.det_dir),
                "split": args.split,
                "sequences": seq_ids,
                "tracker": trk_cfg,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()

