"""Run the official BiDAStereo model on a rectified stereo video."""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


BIDA_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/bidavideo"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--iters", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.keyframe_dir = args.keyframe_dir.resolve()
    args.checkpoint = args.checkpoint.resolve()
    args.output_dir = args.output_dir.resolve()
    sys.path.insert(0, str(BIDA_ROOT.parent))
    os.chdir(BIDA_ROOT)
    from bidavideo.models.core.bidastereo import BiDAStereo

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

    stereo_frames = []
    native_height = native_width = 0
    for left_path, right_path in zip(left_paths, right_paths):
        pair = []
        for image_path in (left_path, right_path):
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise IOError(f"Could not read {image_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            native_height, native_width = image.shape[:2]
            pair.append(
                torch.from_numpy(np.ascontiguousarray(image))
                .permute(2, 0, 1)
                .float()
            )
        stereo_frames.append(torch.stack(pair))

    input_width = round(native_width * args.input_height / native_height)
    video = torch.stack(stereo_frames)
    video = F.interpolate(
        video.flatten(0, 1),
        size=(args.input_height, input_width),
        mode="bilinear",
        align_corners=True,
    ).unflatten(0, (args.max_frames, 2))

    model = BiDAStereo(mixed_precision=False).cuda().eval()
    state = torch.load(args.checkpoint, map_location="cpu")
    state = state.get("model", state)
    state = {
        key.removeprefix("module."): value for key, value in state.items()
    }
    model.load_state_dict(state, strict=True)

    batch = defaultdict(list)
    batch["stereo_video"] = video
    with torch.inference_mode():
        disparity = model.forward_batch_test(
            batch, kernel_size=args.max_frames, iters=args.iters
        )["disparity"].cuda()
    disparity = F.interpolate(
        disparity,
        size=(native_height, native_width),
        mode="bilinear",
        align_corners=False,
    )
    disparity *= native_width / input_width

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, prediction in enumerate(disparity):
        np.save(
            args.output_dir / f"disparity_{index:05d}.npy",
            prediction[0].cpu().numpy().astype(np.float32),
        )
    print(f"Wrote {len(disparity)} BiDAStereo predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
