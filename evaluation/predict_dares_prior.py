"""Run the official SCARED-adapted DARES monocular depth model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


DEFAULT_DARES_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/DARES"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dares_root", type=Path, default=DEFAULT_DARES_ROOT)
    parser.add_argument("--image_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.dares_root))
    from networks.dares import DARES

    model = DARES()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint, strict=True)
    model.cuda().eval()

    image_paths = sorted(args.image_dir.glob("*.png"))[: args.max_frames]
    if not image_paths:
        raise RuntimeError(f"No PNG images found in {args.image_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for index, image_path in enumerate(image_paths):
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise IOError(f"Could not read {image_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(
                image, (args.width, args.height), interpolation=cv2.INTER_LINEAR
            )
            tensor = (
                torch.from_numpy(np.ascontiguousarray(image))
                .permute(2, 0, 1)
                .float()
                .div_(255.0)
                .unsqueeze(0)
                .cuda()
            )
            prediction = model(tensor)[("disp", 0)]
            np.save(
                args.output_dir / f"frame_{index:05d}.npy",
                prediction[0, 0].cpu().numpy().astype(np.float32),
            )
            print(f"{index + 1}/{len(image_paths)} {image_path.name}")


if __name__ == "__main__":
    main()
