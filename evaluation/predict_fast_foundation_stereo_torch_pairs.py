"""Run the official Fast-FoundationStereo PyTorch model on SCARED pairs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--fastfs_root", type=Path, default=Path("/tmp/fastfs"))
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--max_disp", type=int, default=192)
    parser.add_argument("--valid_iters", type=int, default=8)
    parser.add_argument("--hierarchical", action="store_true")
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def load_image(path: Path) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Could not read {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return (
        torch.from_numpy(np.ascontiguousarray(image))
        .permute(2, 0, 1)
        .float()
        .unsqueeze(0)
        .cuda()
    )


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.fastfs_root))
    from core.utils.utils import InputPadder

    model = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    model.args.valid_iters = args.valid_iters
    model.args.max_disp = args.max_disp
    if "normalize" not in model.args:
        model.args.normalize = True
    model = model.cuda().eval()

    left_paths = sorted(
        (args.keyframe_dir / "data/left_rectified").glob("*.png")
    )[: args.max_frames]
    right_paths = sorted(
        (args.keyframe_dir / "data/right_rectified").glob("*.png")
    )[: args.max_frames]
    if len(left_paths) != args.max_frames or len(right_paths) != args.max_frames:
        raise RuntimeError(
            f"Need {args.max_frames} pairs, got "
            f"left={len(left_paths)} right={len(right_paths)}"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for index, (left_path, right_path) in enumerate(
            zip(left_paths, right_paths)
        ):
            left = load_image(left_path)
            right = load_image(right_path)
            native_height, native_width = left.shape[-2:]
            input_width = round(native_width * args.input_height / native_height)
            left = F.interpolate(
                left,
                size=(args.input_height, input_width),
                mode="bilinear",
                align_corners=False,
            )
            right = F.interpolate(
                right,
                size=(args.input_height, input_width),
                mode="bilinear",
                align_corners=False,
            )
            padder = InputPadder(left.shape, divis_by=32, force_square=False)
            left, right = padder.pad(left, right)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                if args.hierarchical:
                    disparity = model.run_hierachical(
                        left,
                        right,
                        iters=args.valid_iters,
                        test_mode=True,
                        small_ratio=0.5,
                    )
                else:
                    disparity = model(
                        left,
                        right,
                        iters=args.valid_iters,
                        test_mode=True,
                        optimize_build_volume="pytorch1",
                    )
            disparity = padder.unpad(disparity.float())
            disparity = F.interpolate(
                disparity,
                size=(native_height, native_width),
                mode="bilinear",
                align_corners=False,
            )
            disparity *= native_width / input_width
            np.save(
                args.output_dir / f"disparity_{index:05d}.npy",
                disparity[0, 0].cpu().numpy().astype(np.float32),
            )
            print(f"{index + 1}/{len(left_paths)} {left_path.name}", flush=True)


if __name__ == "__main__":
    main()
