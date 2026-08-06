"""Run one released Lite Any Stereo V2 model on SCARED clips."""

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
    parser.add_argument("--keyframe_dir", type=Path, nargs="+", required=True)
    parser.add_argument("--output_dir", type=Path, nargs="+", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model_size", choices=("s", "m", "l", "h"), default="h")
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--max_disp", type=int, default=192)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--keep_input_resolution", action="store_true")
    return parser.parse_args()


def load_image(path: Path) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Could not read {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float()


def main() -> None:
    args = parse_args()
    if len(args.keyframe_dir) != len(args.output_dir):
        raise ValueError("--keyframe_dir and --output_dir lengths must match")

    sys.path.insert(0, str(args.source.resolve()))
    from core.models import build_model, load_model_weights
    from core.utils.utils import InputPadder

    device = torch.device(f"cuda:{args.gpu}")
    model = build_model(
        "las2",
        fnet_pretrained=False,
        model_size=args.model_size,
        max_disp=args.max_disp,
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    load_model_weights(model, checkpoint, strict=True)
    model = model.to(device).eval()

    for keyframe_dir, output_dir in zip(args.keyframe_dir, args.output_dir):
        data_dir = keyframe_dir / "data"
        left_paths = sorted(
            [*(data_dir / "left_rectified").glob("*.png"),
             *(data_dir / "left_rectified").glob("*.jpg")]
        )[: args.max_frames]
        right_paths = sorted(
            [*(data_dir / "right_rectified").glob("*.png"),
             *(data_dir / "right_rectified").glob("*.jpg")]
        )[: args.max_frames]
        if not left_paths or len(left_paths) != len(right_paths):
            raise RuntimeError(
                f"Pair count mismatch under {data_dir}: "
                f"{len(left_paths)} left, {len(right_paths)} right"
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        for index, (left_path, right_path) in enumerate(
            zip(left_paths, right_paths)
        ):
            left = load_image(left_path)[None].to(device)
            right = load_image(right_path)[None].to(device)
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
            with torch.inference_mode():
                disparity = model(
                    left,
                    right,
                    max_disp=args.max_disp,
                    test_mode=True,
                )
            disparity = padder.unpad(disparity.float())
            if not args.keep_input_resolution:
                disparity = F.interpolate(
                    disparity,
                    size=(native_height, native_width),
                    mode="bilinear",
                    align_corners=False,
                )
                disparity *= native_width / input_width
            np.save(
                output_dir / f"disparity_{index:05d}.npy",
                disparity[0, 0].cpu().numpy().astype(np.float32),
            )
        print(f"Wrote {len(left_paths)} predictions to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
