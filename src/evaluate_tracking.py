"""Evaluate 2D tracking predictions via TrackEval's Kitti2DBox evaluator.

Includes:
  - NumPy 2.x compatibility shim for TrackEval (np.float, np.int, np.bool, etc.).
  - `--sanity-check` mode that replays raw GT label_02 and checks:
      1. Perfect GT replay -> HOTA=100, MOTA=100, IDF1=100, IDSW=0, Frag=0.
      2. Perturbed GT with 1 ID switch -> IDSW increases, AssA/IDF1 drop.
      3. Perturbed GT with 1 missed interval -> Frag increases, MOTA/DetA drop.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml

# NumPy 2.x compatibility shims required by TrackEval
if not hasattr(np, "float"):
    np.float = float  # type: ignore[attr-defined]
if not hasattr(np, "int"):
    np.int = int  # type: ignore[attr-defined]
if not hasattr(np, "bool"):
    np.bool = bool  # type: ignore[attr-defined]
if not hasattr(np, "object"):
    np.object = object  # type: ignore[attr-defined]

from kitti_io import KittiLabel, infer_num_frames, read_kitti_labels, write_kitti_labels


def run_trackeval(
    gt_dir: Path,
    pred_dir: Path,
    image_dir: Path,
    seq_ids: List[str],
    classes: List[str],
    out_dir: Path,
) -> Dict:
    import trackeval  # imported after numpy shims

    with tempfile.TemporaryDirectory(prefix="kitti_te_") as tmp:
        tmp_path = Path(tmp)
        gt_root = tmp_path / "gt"
        trk_root = tmp_path / "trackers"
        seq_map_file = gt_root / "evaluate_tracking.seqmap.training"

        gt_label_dst = gt_root / "label_02"
        gt_label_dst.mkdir(parents=True, exist_ok=True)
        trk_label_dst = trk_root / "candidate" / "data"
        trk_label_dst.mkdir(parents=True, exist_ok=True)

        seq_lines: List[str] = []
        for sid in seq_ids:
            src_gt = gt_dir / f"{sid}.txt"
            src_pred = pred_dir / f"{sid}.txt"
            shutil.copy2(src_gt, gt_label_dst / f"{sid}.txt")
            if src_pred.is_file():
                shutil.copy2(src_pred, trk_label_dst / f"{sid}.txt")
            else:
                (trk_label_dst / f"{sid}.txt").write_text("", encoding="utf-8")
            n_frames = infer_num_frames(sid, image_dir, src_gt)
            seq_lines.append(f"{sid} empty 000000 {n_frames:06d}")

        seq_map_file.write_text("\n".join(seq_lines) + "\n", encoding="utf-8")

        eval_config = trackeval.Evaluator.get_default_eval_config()
        eval_config["DISPLAY_LESS_PROGRESS"] = True
        eval_config["PRINT_RESULTS"] = False
        eval_config["PRINT_ONLY_COMBINED"] = False
        eval_config["OUTPUT_SUMMARY"] = True
        eval_config["OUTPUT_DETAILED"] = True
        eval_config["PLOT_CURVES"] = False

        dataset_config = trackeval.datasets.Kitti2DBox.get_default_dataset_config()
        dataset_config["GT_FOLDER"] = str(gt_root)
        dataset_config["TRACKERS_FOLDER"] = str(trk_root)
        dataset_config["OUTPUT_FOLDER"] = str(out_dir)
        dataset_config["TRACKERS_TO_EVAL"] = ["candidate"]
        dataset_config["CLASSES_TO_EVAL"] = [c.lower() for c in classes]
        dataset_config["SPLIT_TO_EVAL"] = "training"
        dataset_config["SEQMAP_FILE"] = str(seq_map_file)
        dataset_config["SKIP_SPLIT_FOL"] = True
        dataset_config["INPUT_AS_ZIP"] = False
        dataset_config["DO_PREPROC"] = True

        metrics_config = {"METRICS": ["HOTA", "CLEAR", "Identity"], "THRESHOLD": 0.5}
        evaluator = trackeval.Evaluator(eval_config)
        dataset_list = [trackeval.datasets.Kitti2DBox(dataset_config)]
        metrics_list = [
            trackeval.metrics.HOTA(metrics_config),
            trackeval.metrics.CLEAR(metrics_config),
            trackeval.metrics.Identity(metrics_config),
        ]
        output_res, _ = evaluator.evaluate(dataset_list, metrics_list)

        summary: Dict[str, Dict] = {}
        cls_res = output_res["Kitti2DBox"]["candidate"]
        for cls_name in classes:
            ck = cls_name.lower()
            comb = cls_res["COMBINED_SEQ"][ck]
            summary[cls_name] = {
                "combined": _extract_metrics(comb),
                "per_sequence": {
                    sid: _extract_metrics(cls_res[sid][ck]) for sid in seq_ids if sid in cls_res
                },
            }
        return summary


def _extract_metrics(m: Dict) -> Dict[str, float]:
    hota = m["HOTA"]
    clear = m["CLEAR"]
    ident = m["Identity"]
    return {
        "HOTA": round(float(np.mean(hota["HOTA"]) * 100.0), 3),
        "DetA": round(float(np.mean(hota["DetA"]) * 100.0), 3),
        "AssA": round(float(np.mean(hota["AssA"]) * 100.0), 3),
        "MOTA": round(float(clear["MOTA"] * 100.0), 3),
        "IDF1": round(float(ident["IDF1"] * 100.0), 3),
        "IDSW": int(clear["IDSW"]),
        "Frag": int(clear["Frag"]),
        "CLR_TP": int(clear["CLR_TP"]),
        "CLR_FN": int(clear["CLR_FN"]),
        "CLR_FP": int(clear["CLR_FP"]),
    }


def run_sanity_check(gt_dir: Path, image_dir: Path, seq_id: str, out_dir: Path) -> Dict:
    labels = read_kitti_labels(gt_dir / f"{seq_id}.txt")
    car_labels = [l for l in labels if l.obj_type == "Car" and l.track_id >= 0]
    if not car_labels:
        raise RuntimeError(f"Sequence {seq_id} has no Car tracks for sanity check.")

    # Pick the longest continuous Car track for controlled perturbation tests
    by_id: Dict[int, List[KittiLabel]] = {}
    for l in car_labels:
        by_id.setdefault(l.track_id, []).append(l)
    target_id, target_track = max(by_id.items(), key=lambda kv: len(kv[1]))
    target_track = sorted(target_track, key=lambda x: x.frame)
    mid_idx = len(target_track) // 2
    mid_frame = target_track[mid_idx].frame
    gap_start = target_track[max(0, mid_idx - 2)].frame
    gap_end = target_track[min(len(target_track) - 1, mid_idx + 2)].frame

    with tempfile.TemporaryDirectory(prefix="kitti_sanity_") as tmp:
        tmp_path = Path(tmp)
        gt_replay_dir = tmp_path / "gt_replay"
        idsw_dir = tmp_path / "idsw"
        miss_dir = tmp_path / "miss"

        # 1. Exact GT replay (target classes only)
        write_kitti_labels(gt_replay_dir / f"{seq_id}.txt", car_labels, include_score=True)

        # 2. Introduce 1 ID switch halfway through longest track
        idsw_labels = []
        for l in car_labels:
            lc = KittiLabel(**l.__dict__)
            if lc.track_id == target_id and lc.frame >= mid_frame:
                lc.track_id = 999999
            idsw_labels.append(lc)
        write_kitti_labels(idsw_dir / f"{seq_id}.txt", idsw_labels, include_score=True)

        # 3. Introduce 1 missed interval in longest track
        miss_labels = [
            l for l in car_labels if not (l.track_id == target_id and gap_start <= l.frame <= gap_end)
        ]
        write_kitti_labels(miss_dir / f"{seq_id}.txt", miss_labels, include_score=True)

        res_perfect = run_trackeval(gt_dir, gt_replay_dir, image_dir, [seq_id], ["Car"], out_dir / "sanity_perfect")
        res_idsw = run_trackeval(gt_dir, idsw_dir, image_dir, [seq_id], ["Car"], out_dir / "sanity_idsw")
        res_miss = run_trackeval(gt_dir, miss_dir, image_dir, [seq_id], ["Car"], out_dir / "sanity_miss")

    sanity = {
        "seq_id": seq_id,
        "perturbed_track_id": target_id,
        "perfect_gt_replay": res_perfect["Car"]["combined"],
        "one_id_switch": res_idsw["Car"]["combined"],
        "one_missed_interval": res_miss["Car"]["combined"],
    }

    p = sanity["perfect_gt_replay"]
    sw = sanity["one_id_switch"]
    ms = sanity["one_missed_interval"]
    sanity["checks_passed"] = bool(
        p["HOTA"] >= 99.9
        and p["MOTA"] >= 99.9
        and p["IDF1"] >= 99.9
        and p["IDSW"] == 0
        and p["Frag"] == 0
        and sw["IDSW"] >= 1
        and sw["AssA"] < p["AssA"]
        and ms["Frag"] >= 1
        and ms["CLR_FN"] > p["CLR_FN"]
    )
    return sanity


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 2D tracking with TrackEval.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--pred-dir", type=Path, default=None)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--sanity-check", action="store_true")
    parser.add_argument("--sanity-seq", type=str, default="0000")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    gt_dir = Path(cfg["data"]["label_dir"])
    image_dir = Path(cfg["data"]["image_dir"])
    out_root = Path(cfg["project"]["root"]) / "outputs" / "eval"
    out_root.mkdir(parents=True, exist_ok=True)

    if args.sanity_check:
        res = run_sanity_check(gt_dir, image_dir, args.sanity_seq, out_root)
        out_path = out_root / "trackeval_sanity_check.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(json.dumps(res, indent=2))
        print(f"Saved sanity check to {out_path}")
        if not res["checks_passed"]:
            raise SystemExit(1)
        return

    if args.pred_dir is None:
        raise ValueError("--pred-dir is required unless --sanity-check is specified.")

    with Path(cfg["data"]["splits_path"]).open("r", encoding="utf-8") as f:
        split_data = json.load(f)
    seq_ids = split_data["splits"][args.split]
    classes = list(cfg["data"]["target_classes"].keys())
    run_out = out_root / f"track_{args.pred_dir.name}_{args.split}"
    res = run_trackeval(gt_dir, args.pred_dir, image_dir, seq_ids, classes, run_out)
    out_path = out_root / f"track_{args.pred_dir.name}_{args.split}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    print(f"Saved tracking evaluation to {out_path}")


if __name__ == "__main__":
    main()

