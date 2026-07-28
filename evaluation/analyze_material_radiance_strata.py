"""Stratify radiance-commutation gains by natural stereo discrepancy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


CLIPS = ((3, 3), (4, 3), (5, 1))
DISPARITY_SCALE = 128.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scared_root",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/"
            "scared_processed"
        ),
    )
    parser.add_argument(
        "--prediction_root",
        type=Path,
        default=Path("predictions/material_radiance_commutation"),
    )
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/material_radiance_strata.json"),
    )
    return parser.parse_args()


def natural_discrepancy(
    left: np.ndarray,
    right: np.ndarray,
    disparity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = disparity.shape
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )
    map_x = xx - disparity
    right_at_match = np.stack(
        [
            cv2.remap(
                right[..., channel],
                map_x,
                yy,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            for channel in range(3)
        ],
        axis=-1,
    )
    epsilon = 1.0 / 255.0
    discrepancy = np.abs(
        np.log(np.maximum(right_at_match / 255.0, epsilon))
        - np.log(np.maximum(left / 255.0, epsilon))
    ).mean(axis=-1)
    valid = (
        (disparity > 0)
        & (map_x >= 0)
        & (map_x <= width - 1)
        & np.isfinite(discrepancy)
    )
    return discrepancy, valid


def prediction(path: Path, shape: tuple[int, int]) -> np.ndarray:
    value = np.load(path).astype(np.float32).squeeze()
    if value.shape != shape:
        old_width = value.shape[1]
        value = cv2.resize(
            value,
            (shape[1], shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
        value *= shape[1] / old_width
    return value


def clip_strata(
    keyframe_dir: Path,
    paired_dir: Path,
    correct_dir: Path,
    max_frames: int,
) -> dict:
    data_dir = keyframe_dir / "data"
    left_paths = sorted((data_dir / "left_rectified").glob("*.png"))
    right_paths = sorted((data_dir / "right_rectified").glob("*.png"))
    disparity_paths = sorted((data_dir / "disparity").glob("*.png"))
    paired_paths = sorted(paired_dir.glob("disparity_*.npy"))
    correct_paths = sorted(correct_dir.glob("disparity_*.npy"))
    count = min(
        len(left_paths),
        len(right_paths),
        len(disparity_paths),
        len(paired_paths),
        len(correct_paths),
        max_frames,
    )
    if count == 0:
        raise RuntimeError(f"No complete frames under {keyframe_dir}")

    frames = []
    discrepancy_values = []
    for index in range(count):
        left = cv2.imread(str(left_paths[index]), cv2.IMREAD_COLOR)
        right = cv2.imread(str(right_paths[index]), cv2.IMREAD_COLOR)
        disparity = (
            cv2.imread(
                str(disparity_paths[index]), cv2.IMREAD_UNCHANGED
            ).astype(np.float32)
            / DISPARITY_SCALE
        )
        discrepancy, valid = natural_discrepancy(left, right, disparity)
        paired = prediction(paired_paths[index], disparity.shape)
        correct = prediction(correct_paths[index], disparity.shape)
        valid &= (
            np.isfinite(paired)
            & (paired > 0)
            & np.isfinite(correct)
            & (correct > 0)
        )
        frames.append((disparity, paired, correct, discrepancy, valid))
        discrepancy_values.append(discrepancy[valid])

    q25, q75 = np.quantile(
        np.concatenate(discrepancy_values), (0.25, 0.75)
    )
    strata = {}
    for name, selector in (
        ("low_q1", lambda value: value <= q25),
        ("high_q4", lambda value: value >= q75),
    ):
        paired_error = []
        correct_error = []
        for disparity, paired, correct, discrepancy, valid in frames:
            mask = valid & selector(discrepancy)
            paired_error.append(np.abs(paired[mask] - disparity[mask]))
            correct_error.append(np.abs(correct[mask] - disparity[mask]))
        paired_epe = float(np.concatenate(paired_error).mean())
        correct_epe = float(np.concatenate(correct_error).mean())
        strata[name] = {
            "paired_clean_epe_px": paired_epe,
            "correct_epe_px": correct_epe,
            "paired_delta_epe_px": correct_epe - paired_epe,
            "pixels": int(sum(value.size for value in paired_error)),
        }
    return {
        "frames": count,
        "discrepancy_q25": float(q25),
        "discrepancy_q75": float(q75),
        "strata": strata,
    }


def main() -> None:
    args = parse_args()
    per_clip = {}
    for dataset_id, keyframe_id in CLIPS:
        clip = f"d{dataset_id}_k{keyframe_id}"
        per_clip[clip] = clip_strata(
            args.scared_root
            / f"dataset_{dataset_id}"
            / f"keyframe_{keyframe_id}",
            args.prediction_root / "paired_clean" / "held" / clip,
            args.prediction_root / "correct" / "held" / clip,
            args.max_frames,
        )
    low_delta = float(
        np.mean(
            [
                value["strata"]["low_q1"]["paired_delta_epe_px"]
                for value in per_clip.values()
            ]
        )
    )
    high_delta = float(
        np.mean(
            [
                value["strata"]["high_q4"]["paired_delta_epe_px"]
                for value in per_clip.values()
            ]
        )
    )
    gates = {
        "low_discrepancy_quartile_not_worse": low_delta <= 0,
        "high_discrepancy_quartile_improves": high_delta < 0,
        "high_quartile_improves_more_than_low": high_delta < low_delta,
    }
    output = {
        "protocol": {
            "thresholds": "per-clip Q1/Q4 of mean absolute RGB log residual",
            "aggregation": "macro mean of clip-level EPE deltas",
            "frames_per_clip": args.max_frames,
        },
        "per_clip": per_clip,
        "macro_delta_epe_px": {
            "low_q1": low_delta,
            "high_q4": high_delta,
        },
        "gates": gates,
        "strata_gate_pass": all(gates.values()),
    }
    rendered = json.dumps(output, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
