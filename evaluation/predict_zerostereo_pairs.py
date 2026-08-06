"""Run official ZeroStereo RAFT/IGEV checkpoints on SCARED pairs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_model


ZEROSTEREO_ROOT = Path("/tmp/zerostereo")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model", choices=("raft", "igev"), required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--max_disp", type=int, default=192)
    parser.add_argument("--valid_iters", type=int, default=32)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def load_image(path: Path) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Could not read {path}")
    return (
        torch.from_numpy(np.ascontiguousarray(image))
        .permute(2, 0, 1)
        .float()
        .unsqueeze(0)
        .cuda()
    )


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(ZEROSTEREO_ROOT))
    from util.padder import InputPadder

    if args.model == "raft":
        from model.raft_stereo import RAFTStereo

        config = SimpleNamespace(
            hidden_dims=[128, 128, 128],
            corr_implementation="reg",
            shared_backbone=False,
            corr_levels=4,
            corr_radius=4,
            n_downsample=2,
            context_norm="batch",
            slow_fast_gru=False,
            n_gru_layers=3,
        )
        model = RAFTStereo(config)
    else:
        from model.igev_stereo import IGEVStereo

        config = SimpleNamespace(
            hidden_dims=[128, 128, 128],
            corr_levels=2,
            corr_radius=4,
            n_downsample=2,
            n_gru_layers=3,
            max_disp=args.max_disp,
        )
        model = IGEVStereo(config)

    load_model(model, args.checkpoint, strict=False)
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
            padder = InputPadder(left.shape, divis_by=32)
            left, right = padder.pad(left, right)
            if args.model == "raft":
                _, disparity = model(
                    left,
                    right,
                    iters=args.valid_iters,
                    test_mode=True,
                )
                disparity = -disparity
            else:
                disparity = model(
                    left,
                    right,
                    iters=args.valid_iters,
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
            print(f"{index + 1}/{len(left_paths)} {left_path.name}", flush=True)


if __name__ == "__main__":
    main()
