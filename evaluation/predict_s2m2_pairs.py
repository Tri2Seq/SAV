"""Run the official ICCV 2025 S2M2 model on SCARED stereo pairs."""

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
    parser.add_argument("--s2m2_root", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--model_type", choices=("S", "M", "L", "XL"), default="XL")
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--refine_iters", type=int, default=3)
    return parser.parse_args()


def load_image(path: Path) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Could not read {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float()


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.s2m2_root / "src"))
    from s2m2.core.model.s2m2 import S2M2

    configs = {
        "S": (128, 1),
        "M": (192, 2),
        "L": (256, 3),
        "XL": (384, 3),
    }
    channels, transformers = configs[args.model_type]
    model = S2M2(
        feature_channels=channels,
        dim_expansion=1,
        num_transformer=transformers,
        use_positivity=True,
        refine_iter=args.refine_iters,
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.my_load_state_dict(checkpoint["state_dict"])
    model = model.cuda().eval()

    left_paths = sorted(
        (args.keyframe_dir / "data/left_rectified").glob("*.png")
    )[: args.max_frames]
    right_paths = sorted(
        (args.keyframe_dir / "data/right_rectified").glob("*.png")
    )[: args.max_frames]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for index, (left_path, right_path) in enumerate(
            zip(left_paths, right_paths)
        ):
            left = load_image(left_path).unsqueeze(0).cuda()
            right = load_image(right_path).unsqueeze(0).cuda()
            native_height, native_width = left.shape[-2:]
            input_width = round(
                native_width * args.input_height / native_height / 32
            ) * 32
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
            disparity, _, _ = model(left, right)
            disparity = F.interpolate(
                disparity.float(),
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
