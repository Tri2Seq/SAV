"""Run the official AquaStereo ViT-B model on SCARED stereo pairs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--aqua_root", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--input_height", type=int, default=0)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--valid_iters", type=int, default=32)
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
    sys.path.insert(0, str(args.aqua_root))
    from core.AquaStereo import AquaStereo
    from core.utils.utils import InputPadder
    from evaluate_stereo import load_checkpoint_for_eval

    config = SimpleNamespace(
        restore_ckpt=str(args.checkpoint),
        hidden_dims=[128, 128, 128],
        corr_levels=2,
        corr_radius=4,
        n_downsample=2,
        n_gru_layers=3,
        max_disp=768,
        s_disp_range=48,
        m_disp_range=96,
        l_disp_range=192,
        s_disp_interval=1,
        m_disp_interval=2,
        l_disp_interval=4,
        num_perception_frame=2,
        vit_size="vitb",
        mixed_precision=False,
        precision_dtype="float32",
    )
    parallel_model = torch.nn.DataParallel(AquaStereo(config), device_ids=[0])
    load_checkpoint_for_eval(
        parallel_model, str(args.checkpoint), strict=True
    )
    model = parallel_model.module.cuda().eval()

    left_paths = sorted(
        (args.keyframe_dir / "data/left_rectified").glob("*.png")
    )[: args.max_frames]
    right_paths = sorted(
        (args.keyframe_dir / "data/right_rectified").glob("*.png")
    )[: args.max_frames]
    if len(left_paths) != args.max_frames or len(right_paths) != args.max_frames:
        raise RuntimeError(
            f"Need {args.max_frames} stereo pairs, got "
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
            input_width = native_width
            if args.input_height:
                input_width = round(
                    native_width * args.input_height / native_height
                )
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
            padder = InputPadder(left.shape, divis_by=32)
            left, right = padder.pad(left, right)
            disparity = model(
                left, right, iters=args.valid_iters, test_mode=True
            )
            disparity = padder.unpad(disparity).float()
            if disparity.shape[-2:] != (native_height, native_width):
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
