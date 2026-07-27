"""Run one loaded DARES model over several SCARED clips."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


DEFAULT_DARES_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/DARES"
)
DEFAULT_SCARED_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared_processed"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dares_root", type=Path, default=DEFAULT_DARES_ROOT)
    parser.add_argument("--scared_root", type=Path, default=DEFAULT_SCARED_ROOT)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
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

    for clip in args.clips:
        match = re.fullmatch(r"d(\d+)_k(\d+)", clip)
        if match is None:
            raise ValueError(f"Invalid clip: {clip}")
        dataset_id, keyframe_id = map(int, match.groups())
        image_dir = (
            args.scared_root
            / f"dataset_{dataset_id}"
            / f"keyframe_{keyframe_id}"
            / "data"
            / "left_rectified"
        )
        image_paths = sorted(image_dir.glob("*.png"))[: args.max_frames]
        if len(image_paths) != args.max_frames:
            raise RuntimeError(f"Expected {args.max_frames} frames in {image_dir}")
        output_dir = args.output_root / clip
        output_dir.mkdir(parents=True, exist_ok=True)

        with torch.inference_mode():
            for index, image_path in enumerate(image_paths):
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image = cv2.resize(
                    image,
                    (args.width, args.height),
                    interpolation=cv2.INTER_LINEAR,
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
                    output_dir / f"frame_{index:05d}.npy",
                    prediction[0, 0].cpu().numpy().astype(np.float32),
                )
        print(f"{clip}: wrote {len(image_paths)} predictions")


if __name__ == "__main__":
    main()
