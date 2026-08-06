"""Run the official CVPR 2024 MoCha-Stereo model on SCARED pairs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn.functional as F


MOCHA_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/"
    "MoCha-Stereo/MoCha-Stereo"
)
TIMM_VENDOR = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/RobIA/vendor"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base_checkpoint", type=Path)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--valid_iters", type=int, default=32)
    parser.add_argument("--disable_remp", action="store_true")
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
    sys.path.insert(0, str(TIMM_VENDOR))
    sys.path.insert(0, str(MOCHA_ROOT))
    sys.path.insert(0, str(MOCHA_ROOT / "core"))

    import timm

    create_model = timm.create_model

    def create_without_imagenet(*model_args, **model_kwargs):
        model_kwargs["pretrained"] = False
        return create_model(*model_args, **model_kwargs)

    timm.create_model = create_without_imagenet
    from core.mocha_stereo import Mocha
    from core.utils.utils import InputPadder

    config = SimpleNamespace(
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
    parallel_model = torch.nn.DataParallel(Mocha(config))
    state = torch.load(args.checkpoint, map_location="cpu")
    if state.get("mode") == "initial":
        base_state = torch.load(args.base_checkpoint, map_location="cpu")
        parallel_model.load_state_dict(base_state, strict=True)
        parallel_model.module.load_state_dict(
            state["model_state"], strict=False
        )
    elif "model_state" in state:
        parallel_model.module.load_state_dict(state["model_state"], strict=True)
    else:
        parallel_model.load_state_dict(state, strict=True)
    model = parallel_model.module.cuda().eval()
    if args.disable_remp:
        model.REMP.forward = lambda disparity, left, right: torch.zeros_like(
            disparity
        )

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
