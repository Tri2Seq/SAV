"""Fuse two metric-disparity prediction directories with a fixed weight."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary_dir", type=Path, required=True)
    parser.add_argument("--secondary_dir", type=Path, required=True)
    parser.add_argument("--secondary_weight", type=float, required=True)
    parser.add_argument(
        "--temporal_reduction",
        choices=("none", "mean", "median"),
        default="none",
    )
    parser.add_argument("--max_frames", type=int, default=0)
    parser.add_argument("--output_dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.secondary_weight <= 1.0:
        raise ValueError("--secondary_weight must be in [0, 1]")

    primary_paths = sorted(args.primary_dir.glob("disparity_*.npy"))
    secondary_paths = sorted(args.secondary_dir.glob("disparity_*.npy"))
    if args.max_frames > 0:
        primary_paths = primary_paths[: args.max_frames]
        secondary_paths = secondary_paths[: args.max_frames]
    if not primary_paths or [p.name for p in primary_paths] != [
        p.name for p in secondary_paths
    ]:
        raise RuntimeError("Prediction files are empty or do not match")

    primary = np.stack(
        [np.load(path).astype(np.float32) for path in primary_paths]
    )
    secondary = np.stack(
        [np.load(path).astype(np.float32) for path in secondary_paths]
    )
    if primary.shape != secondary.shape:
        raise RuntimeError(
            f"Shape mismatch: {primary.shape} versus {secondary.shape}"
        )

    correction = secondary - primary
    if args.temporal_reduction == "mean":
        correction = np.mean(correction, axis=0, keepdims=True)
    elif args.temporal_reduction == "median":
        correction = np.median(correction, axis=0, keepdims=True)
    prediction = primary + args.secondary_weight * correction

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for primary_path, frame_prediction in zip(primary_paths, prediction):
        if frame_prediction.shape != primary[0].shape:
            raise RuntimeError(
                f"Shape mismatch for {primary_path.name}: "
                f"{frame_prediction.shape} versus {primary[0].shape}"
            )
        np.save(
            args.output_dir / primary_path.name,
            frame_prediction.astype(np.float32),
        )

    print(f"Wrote {len(primary_paths)} predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
