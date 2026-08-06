"""Run the official BridgeDepth model and save raw stereo disparities."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F


DEFAULT_BRIDGEDEPTH_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/OmniDepth"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bridgedepth_root", type=Path, default=DEFAULT_BRIDGEDEPTH_ROOT
    )
    parser.add_argument("--left_dir", type=Path, required=True)
    parser.add_argument("--right_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--max_width", type=int, default=1024)
    parser.add_argument("--max_frames", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.bridgedepth_root))
    from bridgedepth.bridgedepth import BridgeDepth

    left_paths = sorted(args.left_dir.glob("*.png"))
    right_paths = sorted(args.right_dir.glob("*.png"))
    if args.max_frames > 0:
        left_paths = left_paths[: args.max_frames]
        right_paths = right_paths[: args.max_frames]
    if not left_paths or len(left_paths) != len(right_paths):
        raise RuntimeError(
            f"Pair count mismatch: left={len(left_paths)} right={len(right_paths)}"
        )

    model = BridgeDepth.from_pretrained(args.checkpoint).cuda().eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for index, (left_path, right_path) in enumerate(
            zip(left_paths, right_paths)
        ):
            left = imageio.imread(left_path)
            right = imageio.imread(right_path)
            native_height, native_width = left.shape[:2]
            scale = min(
                1.0, args.max_width / max(native_height, native_width)
            )
            if scale < 1.0:
                left = cv2.resize(
                    left, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR
                )
                right = cv2.resize(
                    right, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR
                )
            resized_height, resized_width = left.shape[:2]
            left = (
                torch.as_tensor(left)
                .cuda()
                .float()
                .permute(2, 0, 1)
                .unsqueeze(0)
            )
            right = (
                torch.as_tensor(right)
                .cuda()
                .float()
                .permute(2, 0, 1)
                .unsqueeze(0)
            )
            pad_bottom = (-resized_height) % 32
            pad_right = (-resized_width) % 32
            left = F.pad(left, (0, pad_right, 0, pad_bottom), mode="replicate")
            right = F.pad(
                right, (0, pad_right, 0, pad_bottom), mode="replicate"
            )
            sample = {"img1": left, "img2": right}
            disparity = model(sample)["disp_pred"].clamp_min(1e-3)
            disparity = disparity[:, :resized_height, :resized_width].unsqueeze(
                1
            )
            disparity = F.interpolate(
                disparity,
                size=(native_height, native_width),
                mode="bilinear",
                align_corners=False,
            )
            disparity /= scale
            np.save(
                args.output_dir / f"disparity_{index:05d}.npy",
                disparity[0, 0].cpu().numpy().astype(np.float32),
            )
            print(f"{index + 1}/{len(left_paths)} {left_path.name}")


if __name__ == "__main__":
    main()
