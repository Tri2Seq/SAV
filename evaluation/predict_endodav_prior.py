"""Run the released EndoDAV SCARED video-depth checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


DEFAULT_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/EndoDAV"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endodav_root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.endodav_root))
    from models.endodav.endodav import endodav

    model = endodav(
        encoder="vits",
        features=64,
        out_channels=[48, 96, 192, 384],
        r=4,
        lora_type="ssb",
        image_shape=(224, 280),
        residual_block_indexes=[],
        include_cls_token=True,
        disable_conv_head=True,
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = {
        key: value
        for key, value in checkpoint.items()
        if key in model.state_dict() and hasattr(value, "shape")
    }
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys: {unexpected[:5]}")
    loaded = len(state)
    if loaded < 0.95 * len(model.state_dict()):
        raise RuntimeError(
            f"Loaded only {loaded}/{len(model.state_dict())} parameters; "
            f"missing examples: {missing[:5]}"
        )
    model.cuda().eval()

    paths = sorted(args.image_dir.glob("*.png"))[: args.max_frames]
    if len(paths) != args.max_frames:
        raise RuntimeError(f"Expected {args.max_frames} images in {args.image_dir}")
    frames = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise IOError(f"Could not read {path}")
        frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    prediction = model.infer_video_depth(np.stack(frames))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, disparity in enumerate(prediction):
        np.save(
            args.output_dir / f"frame_{index:05d}.npy",
            disparity.astype(np.float32),
        )
    print(f"Loaded {loaded} tensors and wrote {len(prediction)} frames")


if __name__ == "__main__":
    main()
