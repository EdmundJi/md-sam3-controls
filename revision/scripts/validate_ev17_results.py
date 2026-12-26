#!/usr/bin/env python3
"""Validate completeness and arithmetic consistency of EV17 ablation results."""

import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


CLASS_KEYS = ("BF", "PF", "LND", "VS", "GR", "MCS", "UP")
FRAME_COUNTS = {dataset_id: 74 if dataset_id <= 8 else 299 for dataset_id in range(1, 11)}
EXPECTED_FRAMES = sum(FRAME_COUNTS.values())


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=Path("results/experiments"))
    parser.add_argument("--data-root", type=Path, help="Optionally verify GT class occurrence")
    return parser.parse_args()


def audit_ground_truth(data_root: Path):
    import cv2
    import numpy as np

    from src.data.endovis17 import get_test_sequences, load_gt_mask

    class_frame_counts = {class_id: 0 for class_id in range(1, 8)}
    evaluated_frames = 0
    for sequence in get_test_sequences(str(data_root)):
        height, width = cv2.imread(sequence["frame_files"][0]).shape[:2]
        for local_idx, frame_id in enumerate(sequence["frame_ids"]):
            if local_idx == 0:
                continue
            gt = load_gt_mask(sequence["gt_dir"], frame_id, height, width)
            if gt is None:
                continue
            for class_id in np.unique(gt):
                class_id = int(class_id)
                if class_id in class_frame_counts:
                    class_frame_counts[class_id] += 1
            evaluated_frames += 1

    assert evaluated_frames == EXPECTED_FRAMES, evaluated_frames
    assert all(class_frame_counts.values()), class_frame_counts
    print(f"GT class-positive frame counts: {class_frame_counts}")


def validate_experiment(path: Path, config_name: str, seed: int):
    required = ("config.yaml", "metrics.json", "per_video.csv")
    missing = [name for name in required if not (path / name).is_file()]
    assert not missing, f"{path}: missing {missing}"

    with (path / "config.yaml").open() as f:
        config = yaml.safe_load(f)
    assert config["experiment_id"] == config_name, path
    assert config["seed"] == seed, path

    with (path / "metrics.json").open() as f:
        metrics = json.load(f)
    assert metrics["num_frames"] == EXPECTED_FRAMES, path
    per_class = metrics["per_class"]
    expected_mciou = round(sum(per_class[key] for key in CLASS_KEYS) / len(CLASS_KEYS), 2)
    assert metrics["mciou"] == expected_mciou, (path, metrics["mciou"], expected_mciou)

    with (path / "per_video.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10, path
    weighted_ciou = sum(
        float(row["challenge_iou"]) * FRAME_COUNTS[int(row["dataset_id"])]
        for row in rows
    ) / EXPECTED_FRAMES
    assert abs(weighted_ciou - metrics["challenge_iou"]) <= 0.01, (
        path,
        weighted_ciou,
        metrics["challenge_iou"],
    )
    return metrics


def main():
    args = parse_args()
    if args.data_root:
        audit_ground_truth(args.data_root)

    for config_name in (f"C{i}" for i in range(8)):
        seed_metrics = []
        for seed in (1, 2, 3):
            path = args.results_root / f"{config_name}_seed{seed}"
            seed_metrics.append(validate_experiment(path, config_name, seed))
        assert seed_metrics[0] == seed_metrics[1] == seed_metrics[2], config_name
        metrics = seed_metrics[0]
        print(
            f"{config_name}: CIoU={metrics['challenge_iou']:.2f}, "
            f"mcIoU={metrics['mciou']:.2f}, seeds identical"
        )


if __name__ == "__main__":
    main()
