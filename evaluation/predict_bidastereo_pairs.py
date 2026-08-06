"""Run the official ECCV 2024 BiDA-Stereo model on a SCARED sequence."""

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
    parser.add_argument("--bidastereo_root", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--kernel_size", type=int, default=10)
    parser.add_argument("--valid_iters", type=int, default=20)
    return parser.parse_args()


def load_image(path: Path, height: int) -> tuple[torch.Tensor, tuple[int, int]]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Could not read {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    native_size = image.shape[:2]
    width = round(native_size[1] * height / native_size[0])
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float()
    return tensor, native_size


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.bidastereo_root.parent))
    sys.path.insert(0, str(args.bidastereo_root))

    from bidastereo.models.core.bidastereo import BiDAStereo

    model = BiDAStereo(mixed_precision=False)
    state = torch.load(args.checkpoint, map_location="cpu")["model"]
    model.load_state_dict(state, strict=True)
    model = model.cuda().eval()

    left_paths = sorted(
        (args.keyframe_dir / "data/left_rectified").glob("*.png")
    )[: args.max_frames]
    right_paths = sorted(
        (args.keyframe_dir / "data/right_rectified").glob("*.png")
    )[: args.max_frames]
    left, native_size = zip(
        *(load_image(path, args.input_height) for path in left_paths)
    )
    right = [load_image(path, args.input_height)[0] for path in right_paths]
    video = torch.stack(
        [torch.stack(left, dim=0), torch.stack(right, dim=0)], dim=1
    )

    with torch.inference_mode():
        disparity = model.forward_batch_test(
            {"stereo_video": video},
            kernel_size=args.kernel_size,
            iters=args.valid_iters,
        )["disparity"]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, prediction in enumerate(disparity):
        height, width = native_size[index]
        prediction = F.interpolate(
            prediction[None],
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        prediction *= width / video.shape[-1]
        np.save(
            args.output_dir / f"disparity_{index:05d}.npy",
            prediction[0, 0].numpy().astype(np.float32),
        )


if __name__ == "__main__":
    main()
