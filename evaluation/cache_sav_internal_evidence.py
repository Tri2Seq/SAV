"""Cache frozen StereoAnyVideo disparity and native internal evidence."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from predict_sav_scared import load_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, nargs="+", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, nargs="+", required=True)
    parser.add_argument("--max_frames", type=int, default=30)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--iters", type=int, default=20)
    return parser.parse_args()


def cache_clip(
    model,
    keyframe_dir: Path,
    output_dir: Path,
    max_frames: int,
    input_height: int,
    iters: int,
) -> None:
    video = load_video(keyframe_dir, max_frames, "none", 32.0)
    num_frames, _, _, native_height, native_width = video.shape
    input_width = round(native_width * input_height / native_height)
    resized = F.interpolate(
        video.flatten(0, 1),
        size=(input_height, input_width),
        mode="bilinear",
        align_corners=False,
    ).unflatten(0, (num_frames, 2))

    with torch.inference_mode():
        predictions = model.model.forward_batch_test(
            {"stereo_video": resized},
            iters=iters,
            return_native_features=True,
        )

    disparity = F.interpolate(
        predictions["disparity"].float(),
        size=(native_height, native_width),
        mode="bilinear",
        align_corners=False,
    )
    disparity *= native_width / input_width
    features = predictions["native_features"]
    if disparity.shape[0] != num_frames:
        raise RuntimeError(
            f"Expected {num_frames} frames, got {disparity.shape[0]}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(num_frames):
        np.savez(
            output_dir / f"evidence_{index:05d}.npz",
            disparity=disparity[index, 0].numpy().astype(np.float32),
            vda=features["vda"][index].numpy().astype(np.float16),
            correlation=features["correlation"][index]
            .numpy()
            .astype(np.float16),
            update=features["update"][index].numpy().astype(np.float16),
        )
    print(f"Wrote {num_frames} evidence files to {output_dir}")


def main() -> None:
    args = parse_args()
    if len(args.keyframe_dir) != len(args.output_dir):
        raise ValueError("--keyframe_dir and --output_dir lengths must match")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from stereoanyvideo.models.stereoanyvideo_model import StereoAnyVideoModel

    model = StereoAnyVideoModel(model_weights=str(args.checkpoint)).eval()
    for keyframe_dir, output_dir in zip(args.keyframe_dir, args.output_dir):
        cache_clip(
            model,
            keyframe_dir,
            output_dir,
            args.max_frames,
            args.input_height,
            args.iters,
        )


if __name__ == "__main__":
    main()
