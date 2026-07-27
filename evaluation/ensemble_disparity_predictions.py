"""Average matching disparity prediction directories."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dirs", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--reduction", choices=("mean", "median"), default="mean"
    )
    parser.add_argument("--max_frames", type=int, default=0)
    parser.add_argument("--output_dir", type=Path, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    path_groups = [
        sorted(directory.glob("disparity_*.npy"))
        for directory in args.input_dirs
    ]
    if args.max_frames:
        path_groups = [
            paths[: args.max_frames] for paths in path_groups
        ]
    names = [[path.name for path in paths] for paths in path_groups]
    if not names[0] or any(group != names[0] for group in names[1:]):
        raise RuntimeError("Input prediction files are empty or do not match")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for frame_paths in zip(*path_groups):
        predictions = np.stack(
            [
                np.load(path).astype(np.float32).squeeze()
                for path in frame_paths
            ]
        )
        if args.reduction == "mean":
            prediction = predictions.mean(axis=0)
        else:
            prediction = np.median(predictions, axis=0)
        np.save(
            args.output_dir / frame_paths[0].name,
            prediction.astype(np.float32),
        )
    print(
        f"Wrote {len(names[0])} {args.reduction}-ensemble predictions "
        f"from {len(args.input_dirs)} inputs to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
