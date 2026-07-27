"""Robust subpixel refinement from locally normalized stereo phase residuals."""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCARED = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared_processed"
)
TRAIN = (
    "d1_k1 d1_k2 d1_k3 d2_k1 d2_k2 d2_k3 d2_k4 "
    "d3_k1 d3_k2 d3_k4 d4_k1 d4_k2 d4_k4 "
    "d5_k2 d5_k3 d5_k4"
).split()
VAL = "d3_k3 d4_k3 d5_k1".split()
CONFIRM = "d6_k1 d6_k2 d6_k3 d6_k4 d7_k1 d7_k2 d7_k3 d7_k4".split()
TEST = "d8_k0 d8_k1 d8_k2 d8_k3 d9_k0 d9_k1 d9_k2 d9_k3".split()


def clip_numbers(clip: str):
    return map(int, re.fullmatch(r"d(\d+)_k(\d+)", clip).groups())


def normalize_local(image: np.ndarray, size: int = 9) -> np.ndarray:
    mean = cv2.boxFilter(image, -1, (size, size), normalize=True)
    square_mean = cv2.boxFilter(
        image * image, -1, (size, size), normalize=True
    )
    standard_deviation = np.sqrt(
        np.maximum(square_mean - mean * mean, 1e-4)
    )
    return (image - mean) / standard_deviation


def phase_update(left, right, disparity):
    height, width = disparity.shape
    left = cv2.resize(left, (width, height), interpolation=cv2.INTER_AREA)
    right = cv2.resize(right, (width, height), interpolation=cv2.INTER_AREA)
    left = normalize_local(left.astype(np.float32) / 255.0)
    right = normalize_local(right.astype(np.float32) / 255.0)
    right_gradient = cv2.Sobel(
        right, cv2.CV_32F, 1, 0, ksize=3, scale=0.125
    )
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    sample_x = grid_x - disparity
    warped = cv2.remap(
        right,
        sample_x,
        grid_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT101,
    )
    warped_gradient = cv2.remap(
        right_gradient,
        sample_x,
        grid_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT101,
    )
    residual = left - warped
    robust_weight = 1.0 / (1.0 + (residual / 0.5) ** 2)
    numerator = cv2.boxFilter(
        robust_weight * residual * warped_gradient,
        -1,
        (5, 5),
        normalize=False,
    )
    denominator = cv2.boxFilter(
        robust_weight * warped_gradient * warped_gradient,
        -1,
        (5, 5),
        normalize=False,
    )
    update = -numerator / np.maximum(denominator, 0.05)
    update[(sample_x < 1) | (sample_x > width - 2)] = 0
    return np.clip(update, -2.0, 2.0).astype(np.float32)


def clip_data(clip: str, split: str):
    cache_split = (
        "val" if split == "val" else ("train" if split == "confirm" else split)
    )
    cache = np.load(
        ROOT / "predictions/temporal_gate_cache" / cache_split / f"{clip}.npz"
    )
    primary = cache["primary"].astype(np.float32)
    target = cache["ground_truth"].astype(np.float32)
    valid = cache["valid"].astype(bool)
    dataset, keyframe = clip_numbers(clip)
    data = (
        SCARED / f"dataset_{dataset}" / f"keyframe_{keyframe}" / "data"
    )
    left_paths = sorted((data / "left_rectified").glob("*.png"))[: len(primary)]
    right_paths = sorted((data / "right_rectified").glob("*.png"))[: len(primary)]
    updates = []
    for left_path, right_path, disparity in zip(
        left_paths, right_paths, primary
    ):
        left = cv2.imread(str(left_path), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(right_path), cv2.IMREAD_GRAYSCALE)
        updates.append(phase_update(left, right, disparity))
    return primary, np.stack(updates), target, valid


def fit_coefficient():
    numerator = 0.0
    denominator = 0.0
    for clip in TRAIN:
        primary, update, target, valid = clip_data(clip, "train")
        residual = target - primary
        numerator += float(np.sum(update[valid] * residual[valid]))
        denominator += float(np.sum(update[valid] ** 2))
    return float(np.clip(numerator / max(denominator, 1e-12), -1.0, 1.0))


def metrics(prediction, target, valid):
    error = np.abs(prediction[valid] - target[valid])
    temporal = []
    for time in range(1, len(prediction)):
        mask = valid[time] & valid[time - 1]
        temporal.append(
            float(
                np.mean(
                    np.abs(
                        prediction[time][mask]
                        - prediction[time - 1][mask]
                        - target[time][mask]
                        + target[time - 1][mask]
                    )
                )
            )
        )
    return {
        "epe": float(error.mean()),
        "bad2": float(np.mean(error > 2) * 100),
        "disparity_dtce": float(np.mean(temporal)),
    }


def evaluate(clips, split, coefficient):
    rows = {}
    for clip in clips:
        primary, update, target, valid = clip_data(clip, split)
        rows[clip] = {
            "sav": metrics(primary, target, valid),
            "phase_refinement": metrics(
                primary + coefficient * update, target, valid
            ),
        }
    macro = {
        method: {
            metric: float(np.mean([rows[c][method][metric] for c in clips]))
            for metric in ("epe", "bad2", "disparity_dtce")
        }
        for method in ("sav", "phase_refinement")
    }
    return rows, macro


def main() -> None:
    coefficient = fit_coefficient()
    output = {
        "coefficient": coefficient,
        "fit": "closed-form L2 on d1--5 training clips",
    }
    for name, clips, split in (
        ("validation", VAL, "val"),
        ("confirmation", CONFIRM, "confirm"),
        ("test", TEST, "test"),
    ):
        rows, macro = evaluate(clips, split, coefficient)
        output[name] = rows
        output[f"{name}_macro"] = macro
    path = ROOT / "predictions/normalized_phase_refinement.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
