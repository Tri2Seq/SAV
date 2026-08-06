"""Run the unmodified DEFOM-Stereo model on a directory of stereo pairs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


DEFAULT_DEFOM_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/DEFOM-Stereo"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--defom_root", type=Path, default=DEFAULT_DEFOM_ROOT)
    parser.add_argument("--left_dir", type=Path, required=True)
    parser.add_argument("--right_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--adapter_checkpoint", type=Path)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--max_frames", type=int, default=0)
    parser.add_argument("--valid_iters", type=int, default=32)
    parser.add_argument("--scale_iters", type=int, default=8)
    parser.add_argument("--mixed_precision", action="store_true")
    return parser.parse_args()


def model_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        dinov2_encoder="vitl",
        idepth_scale=0.5,
        hidden_dims=[128, 128, 128],
        corr_implementation="reg",
        shared_backbone=False,
        corr_levels=2,
        corr_radius=4,
        scale_list=[0.125, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
        scale_corr_radius=2,
        n_downsample=2,
        context_norm="batch",
        n_gru_layers=3,
        mixed_precision=args.mixed_precision,
    )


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
    sys.path.insert(0, str(args.defom_root))
    sys.path.insert(0, str(args.defom_root / "core"))
    from core.defom_stereo import DEFOMStereo
    from core.utils.utils import InputPadder

    left_paths = sorted(args.left_dir.glob("*.png"))
    right_paths = sorted(args.right_dir.glob("*.png"))
    if args.max_frames > 0:
        left_paths = left_paths[: args.max_frames]
        right_paths = right_paths[: args.max_frames]
    if not left_paths or len(left_paths) != len(right_paths):
        raise RuntimeError(
            f"Pair count mismatch: left={len(left_paths)} right={len(right_paths)}"
        )

    model = DEFOMStereo(model_args(args))
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint.get("model", checkpoint), strict=True)
    if args.adapter_checkpoint is not None:
        adapter = torch.load(args.adapter_checkpoint, map_location="cpu")
        model.load_state_dict(adapter["adapter"], strict=False)
    model.cuda().eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for index, (left_path, right_path) in enumerate(zip(left_paths, right_paths)):
            image1 = load_image(left_path)
            image2 = load_image(right_path)
            native_height, native_width = image1.shape[-2:]
            input_width = round(native_width * args.input_height / native_height)
            image1 = F.interpolate(
                image1,
                size=(args.input_height, input_width),
                mode="bilinear",
                align_corners=False,
            )
            image2 = F.interpolate(
                image2,
                size=(args.input_height, input_width),
                mode="bilinear",
                align_corners=False,
            )
            padder = InputPadder(image1.shape, divis_by=32)
            image1, image2 = padder.pad(image1, image2)
            disparity = model(
                image1,
                image2,
                iters=args.valid_iters,
                scale_iters=args.scale_iters,
                test_mode=True,
            )
            disparity = padder.unpad(disparity).float()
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
            print(f"{index + 1}/{len(left_paths)} {left_path.name}")


if __name__ == "__main__":
    main()
