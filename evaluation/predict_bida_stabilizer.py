"""Apply the official BiDAStabilizer to an existing disparity video."""

from __future__ import annotations

import argparse
import os
import sys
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
    parser.add_argument("--disparity_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(BIDA_ROOT.parent))
    os.chdir(BIDA_ROOT)
    from bidavideo.models.core.bidastabilizer import BiDAStabilizer

    left_paths = sorted(
        (args.keyframe_dir / "data/left_rectified").glob("*.png")
    )[: args.max_frames]
    disparity_paths = sorted(
        args.disparity_dir.glob("disparity_*.npy")
    )[: args.max_frames]
    if len(left_paths) != args.max_frames or len(disparity_paths) != args.max_frames:
        raise RuntimeError(
            f"Need {args.max_frames} frames, got images={len(left_paths)} "
            f"disparities={len(disparity_paths)}"
        )

    images = []
    disparities = []
    native_height = native_width = 0
    for image_path, disparity_path in zip(left_paths, disparity_paths):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise IOError(f"Could not read {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        native_height, native_width = image.shape[:2]
        images.append(
            torch.from_numpy(np.ascontiguousarray(image))
            .permute(2, 0, 1)
            .float()
        )
        disparities.append(
            torch.from_numpy(np.load(disparity_path).astype(np.float32))[None]
        )

    input_width = round(native_width * args.input_height / native_height)
    video = F.interpolate(
        torch.stack(images),
        size=(args.input_height, input_width),
        mode="bilinear",
        align_corners=False,
    )
    disparity = F.interpolate(
        torch.stack(disparities),
        size=(args.input_height, input_width),
        mode="bilinear",
        align_corners=False,
    )
    disparity *= input_width / native_width

    model = BiDAStabilizer().cuda().eval()
    state = torch.load(args.checkpoint, map_location="cpu")
    state = state.get("model", state)
    state = {
        key.removeprefix("module."): value for key, value in state.items()
    }
    model.load_state_dict(state, strict=True)

    with torch.inference_mode():
        stabilized = model.forward_batch(
            video.cuda(),
            -disparity.cuda(),
            kernel_size=args.max_frames,
        ).squeeze(1).abs()
    stabilized = F.interpolate(
        stabilized,
        size=(native_height, native_width),
        mode="bilinear",
        align_corners=False,
    )
    stabilized *= native_width / input_width

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, prediction in enumerate(stabilized):
        np.save(
            args.output_dir / f"disparity_{index:05d}.npy",
            prediction[0].cpu().numpy().astype(np.float32),
        )
    print(f"Wrote {len(stabilized)} stabilized predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
