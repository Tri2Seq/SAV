"""Apply a trained temporal reliability gate at native output resolution."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from temporal_reliability_gate import (
    TemporalReliabilityGate,
    build_clip,
    prediction_stack,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--primary_dir", type=Path, required=True)
    parser.add_argument("--secondary_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--feature_cache", type=Path)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.feature_cache is None:
        clip = build_clip(
            args.keyframe_dir,
            args.primary_dir,
            args.secondary_dir,
            args.height,
            args.width,
            args.max_frames,
            with_ground_truth=False,
        )
        features = clip["features"]
    else:
        features = np.load(args.feature_cache)["features"]
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = TemporalReliabilityGate(checkpoint["input_channels"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    with torch.inference_mode():
        gate = model(torch.from_numpy(features)[None])[0, 0].numpy()

    primary = prediction_stack(args.primary_dir, args.max_frames)
    secondary = prediction_stack(args.secondary_dir, args.max_frames)
    correction = (secondary - primary).mean(axis=0)
    gate = cv2.resize(
        gate,
        (primary.shape[-1], primary.shape[-2]),
        interpolation=cv2.INTER_LINEAR,
    )
    prediction = primary + gate * correction
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(prediction):
        np.save(
            args.output_dir / f"disparity_{index:05d}.npy",
            frame.astype(np.float32),
        )
    print(
        f"Wrote {len(prediction)} predictions; "
        f"gate mean={gate.mean():.4f}"
    )


if __name__ == "__main__":
    main()
