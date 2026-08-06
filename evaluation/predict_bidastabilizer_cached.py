"""Apply the official BiDAStabilizer to cached stereo disparities."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--prediction_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--bidavideo_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--kernel_size", type=int, default=20)
    return parser.parse_args()


def numeric_key(path: Path) -> int:
    return int(path.stem.split("_")[-1])


def main() -> None:
    args = parse_args()
    keyframe_dir = args.keyframe_dir.resolve()
    prediction_dir = args.prediction_dir.resolve()
    output_dir = args.output_dir.resolve()
    bidavideo_root = args.bidavideo_root.resolve()
    checkpoint = args.checkpoint.resolve()

    sys.path.insert(0, str(bidavideo_root.parent))
    os.chdir(bidavideo_root)
    from bidavideo.models.core.bidastabilizer import BiDAStabilizer

    image_paths = sorted(
        (keyframe_dir / "data" / "left_rectified").glob("*.png"),
        key=numeric_key,
    )[: args.max_frames]
    prediction_paths = sorted(
        prediction_dir.glob("disparity_*.npy"),
        key=numeric_key,
    )[: args.max_frames]
    native_height, native_width = cv2.imread(str(image_paths[0])).shape[:2]
    input_width = round(native_width * args.input_height / native_height)

    images = []
    disparities = []
    for image_path, prediction_path in zip(image_paths, prediction_paths):
        image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
        images.append(torch.from_numpy(image).permute(2, 0, 1).float())
        disparities.append(
            torch.from_numpy(np.load(prediction_path).squeeze()).float()[None]
        )
    video = F.interpolate(
        torch.stack(images),
        size=(args.input_height, input_width),
        mode="bilinear",
        align_corners=True,
    )
    cached_disparity = torch.stack(disparities)
    cached_width = cached_disparity.shape[-1]
    disparity = F.interpolate(
        cached_disparity,
        size=(args.input_height, input_width),
        mode="bilinear",
        align_corners=True,
    )
    disparity *= input_width / cached_width

    stabilizer = BiDAStabilizer().cuda().eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    stabilizer.load_state_dict(state.get("model", state), strict=True)
    with torch.inference_mode():
        prediction = stabilizer.forward_batch(
            video.cuda(),
            -disparity.cuda(),
            kernel_size=args.kernel_size,
        ).squeeze(1).abs()
    prediction = F.interpolate(
        prediction,
        size=(native_height, native_width),
        mode="bilinear",
        align_corners=True,
    )
    prediction *= native_width / input_width

    output_dir.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(prediction):
        np.save(
            output_dir / f"disparity_{index:05d}.npy",
            frame[0].cpu().numpy().astype(np.float32),
        )
    print(f"Wrote {len(prediction)} stabilized disparities to {output_dir}")


if __name__ == "__main__":
    main()
