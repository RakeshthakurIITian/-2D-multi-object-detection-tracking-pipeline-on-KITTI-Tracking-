"""Inventory all 21 KITTI Tracking label_02 sequences and freeze a 13/4/4 sequence split."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml

from kitti_io import infer_num_frames, read_kitti_labels


def inventory_sequences(label_dir: Path, image_dir: Path) -> List[Dict]:
    records: List[Dict] = []
    label_files = sorted(label_dir.glob("*.txt"))
    for lf in label_files:
        seq_id = lf.stem
        labels = read_kitti_labels(lf)
        num_frames = infer_num_frames(seq_id, image_dir, lf)
        type_counts = Counter(l.obj_type for l in labels)
        car_ids = {l.track_id for l in labels if l.obj_type == "Car" and l.track_id >= 0}
        ped_ids = {l.track_id for l in labels if l.obj_type == "Pedestrian" and l.track_id >= 0}
        cyc_ids = {l.track_id for l in labels if l.obj_type == "Cyclist" and l.track_id >= 0}
        car_occ = Counter(l.occluded for l in labels if l.obj_type == "Car")
        ped_occ = Counter(l.occluded for l in labels if l.obj_type == "Pedestrian")
        records.append(
            {
                "seq_id": seq_id,
                "num_frames": num_frames,
                "car_boxes": type_counts["Car"],
                "car_tracks": len(car_ids),
                "car_occ_0": car_occ[0],
                "car_occ_1": car_occ[1],
                "car_occ_2": car_occ[2],
                "car_occ_3": car_occ[3],
                "ped_boxes": type_counts["Pedestrian"],
                "ped_tracks": len(ped_ids),
                "ped_occ_0": ped_occ[0],
                "ped_occ_1": ped_occ[1],
                "ped_occ_2": ped_occ[2],
                "ped_occ_3": ped_occ[3],
                "cyclist_boxes": type_counts["Cyclist"],
                "cyclist_tracks": len(cyc_ids),
                "van_boxes": type_counts["Van"],
                "person_sitting_boxes": type_counts["Person_sitting"],
                "dontcare_boxes": type_counts["DontCare"],
            }
        )
    return records


def choose_stratified_split(
    records: List[Dict],
    n_train: int = 13,
    n_val: int = 4,
    n_test: int = 4,
    seed: int = 42,
    num_trials: int = 20000,
) -> Dict[str, List[str]]:
    """Random-search stratified assignment matching target proportions of frames, Car, and Pedestrian tracks/occlusions."""
    assert n_train + n_val + n_test == len(records)
    rng = np.random.default_rng(seed)

    # Feature matrix across sequences: frames, car_tracks, ped_tracks, car_boxes, ped_boxes, ped_occ12, car_occ12
    feats = np.array(
        [
            [
                r["num_frames"],
                r["car_tracks"],
                r["ped_tracks"],
                r["car_boxes"],
                r["ped_boxes"],
                r["car_occ_1"] + r["car_occ_2"],
                r["ped_occ_1"] + r["ped_occ_2"],
            ]
            for r in records
        ],
        dtype=np.float64,
    )
    totals = feats.sum(axis=0)
    totals[totals == 0] = 1.0
    ratios = feats / totals  # fraction of dataset contributed by each sequence

    target_train = n_train / len(records)
    target_val = n_val / len(records)
    target_test = n_test / len(records)

    # Emphasize Pedestrian track balance (often sparse across KITTI drives) + Car tracks + occluded counts
    weights = np.array([1.0, 2.0, 3.5, 1.0, 2.0, 1.0, 2.0])

    best_score = float("inf")
    best_perm = None
    seq_ids = [r["seq_id"] for r in records]
    idx = np.arange(len(records))

    for _ in range(num_trials):
        perm = rng.permutation(idx)
        tr_i = perm[:n_train]
        va_i = perm[n_train : n_train + n_val]
        te_i = perm[n_train + n_val :]

        # Require both val and test to contain non-trivial pedestrian tracks (>= 5)
        if feats[va_i, 2].sum() < 5 or feats[te_i, 2].sum() < 5:
            continue

        tr_err = np.abs(ratios[tr_i].sum(axis=0) - target_train)
        va_err = np.abs(ratios[va_i].sum(axis=0) - target_val)
        te_err = np.abs(ratios[te_i].sum(axis=0) - target_test)
        score = float((weights * (tr_err + va_err + te_err)).sum())
        if score < best_score:
            best_score = score
            best_perm = perm.copy()

    if best_perm is None:
        raise RuntimeError("Failed to find a valid stratified split.")

    return {
        "train": sorted(seq_ids[i] for i in best_perm[:n_train]),
        "val": sorted(seq_ids[i] for i in best_perm[n_train : n_train + n_val]),
        "test": sorted(seq_ids[i] for i in best_perm[n_train + n_val :]),
    }


def summarize_split(records: List[Dict], splits: Dict[str, List[str]]) -> Dict[str, Dict]:
    by_id = {r["seq_id"]: r for r in records}
    summary: Dict[str, Dict] = {}
    keys = [
        "num_frames",
        "car_boxes",
        "car_tracks",
        "car_occ_1",
        "car_occ_2",
        "ped_boxes",
        "ped_tracks",
        "ped_occ_1",
        "ped_occ_2",
        "van_boxes",
        "person_sitting_boxes",
        "dontcare_boxes",
    ]
    for name, seqs in splits.items():
        summary[name] = {
            "sequences": seqs,
            "num_sequences": len(seqs),
            **{k: sum(by_id[s][k] for s in seqs) for k in keys},
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Inventory KITTI label_02 and freeze splits.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--force", action="store_true", help="Overwrite an existing splits.json")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    label_dir = Path(cfg["data"]["label_dir"])
    image_dir = Path(cfg["data"]["image_dir"])
    splits_path = Path(cfg["data"]["splits_path"])
    if splits_path.exists() and not args.force:
        print(f"Split manifest already exists at {splits_path}. Use --force to overwrite.")
        return

    records = inventory_sequences(label_dir, image_dir)
    sc = cfg["data"]["split_counts"]
    splits = choose_stratified_split(
        records,
        n_train=int(sc["train"]),
        n_val=int(sc["val"]),
        n_test=int(sc["test"]),
        seed=int(cfg["project"]["seed"]),
    )
    summary = summarize_split(records, splits)

    payload = {
        "seed": int(cfg["project"]["seed"]),
        "frozen": True,
        "splits": splits,
        "summary": summary,
        "sequences": records,
    }
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    with splits_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved frozen split manifest to {splits_path}\n")
    for split_name in ("train", "val", "test"):
        s = summary[split_name]
        print(
            f"{split_name.upper():5s} ({s['num_sequences']:2d} seqs): {s['sequences']}\n"
            f"      frames={s['num_frames']:4d} | "
            f"Car: {s['car_tracks']:3d} tracks, {s['car_boxes']:5d} boxes (occ1/2={s['car_occ_1']}/{s['car_occ_2']}) | "
            f"Ped: {s['ped_tracks']:3d} tracks, {s['ped_boxes']:5d} boxes (occ1/2={s['ped_occ_1']}/{s['ped_occ_2']})"
        )


if __name__ == "__main__":
    main()

