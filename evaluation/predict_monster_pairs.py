"""Run a MonSter base checkpoint plus optional SCARED delta on stereo pairs."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


MONSTER_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/MonSter"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left_dir", type=Path, required=True)
    parser.add_argument("--right_dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=MONSTER_ROOT / "pretrained/mix_all.pth",
    )
    parser.add_argument("--delta_checkpoint", type=Path)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--max_frames", type=int, default=0)
    parser.add_argument("--valid_iters", type=int, default=32)
    return parser.parse_args()


def model_args() -> argparse.Namespace:
    return argparse.Namespace(
        encoder="vitl",
        hidden_dims=[128, 128, 128],
        corr_implementation="reg",
        shared_backbone=False,
        corr_levels=2,
        corr_radius=4,
        n_downsample=2,
        slow_fast_gru=False,
        n_gru_layers=3,
        max_disp=192,
        mixed_precision=False,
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
    sys.path.insert(0, str(MONSTER_ROOT))
    sys.path.insert(0, str(MONSTER_ROOT / "Depth-Anything-V2-list3"))
    from core.monster import Monster
    from core.utils.utils import InputPadder

    previous_cwd = Path.cwd()
    try:
        os.chdir(MONSTER_ROOT)
        model = Monster(model_args())
    finally:
        os.chdir(previous_cwd)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    state = {name.removeprefix("module."): value for name, value in state.items()}
    model.load_state_dict(state, strict=True)
    if args.delta_checkpoint is not None:
        delta = torch.load(
            args.delta_checkpoint, map_location="cpu", weights_only=True
        )["delta"]
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if name in delta:
                    parameter.add_(delta[name])
    model.cuda().eval()

    left_paths = sorted(args.left_dir.glob("*.png"))
    right_paths = sorted(args.right_dir.glob("*.png"))
    if args.max_frames > 0:
        left_paths = left_paths[: args.max_frames]
        right_paths = right_paths[: args.max_frames]
    if not left_paths or len(left_paths) != len(right_paths):
        raise RuntimeError(
            f"Pair count mismatch: left={len(left_paths)} right={len(right_paths)}"
        )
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
                image1, image2, iters=args.valid_iters, test_mode=True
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
