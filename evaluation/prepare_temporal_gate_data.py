"""Prepare low-resolution training clips for the temporal reliability gate."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from temporal_reliability_gate import build_clip, read_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split_file", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--primary_root", type=Path, required=True)
    parser.add_argument("--secondary_root", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for dataset_id, keyframe_id in read_split(args.split_file):
        clip = build_clip(
            args.data_root
            / f"dataset_{dataset_id}"
            / f"keyframe_{keyframe_id}",
            args.primary_root / f"d{dataset_id}_k{keyframe_id}",
            args.secondary_root / f"d{dataset_id}_k{keyframe_id}",
            args.height,
            args.width,
            args.max_frames,
            with_ground_truth=True,
        )
        path = args.output_dir / f"d{dataset_id}_k{keyframe_id}.npz"
        np.savez(path, **clip)
        print(path)


if __name__ == "__main__":
    main()
