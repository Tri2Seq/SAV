"""Build a deterministic RAM-friendly d1--d7 PPMStereo training-window cache."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch

from train_ppm_residual_geometry import read_manifest, training_window


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--windows_per_clip", type=int, default=4)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard_index must be in [0, num_shards)")
    all_clips = read_manifest(args.manifest)
    clips = all_clips[args.shard_index::args.num_shards]
    windows = []
    for clip in clips:
        for _ in range(args.windows_per_clip):
            left, right, target, valid = training_window(
                args.data_root, clip, args.frames, args.height, rng
            )
            windows.append({
                "clip": clip,
                "left": left.byte(),
                "right": right.byte(),
                "target": target.half(),
                "valid": valid,
            })
        print(f"{clip}: {args.windows_per_clip} windows", flush=True)
    payload = {
        "seed": args.seed,
        "height": args.height,
        "frames": args.frames,
        "windows_per_clip": args.windows_per_clip,
        "clips": clips,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "windows": windows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(f"{args.output}: {args.output.stat().st_size / (1024 ** 2):.1f} MiB")


if __name__ == "__main__":
    main()
