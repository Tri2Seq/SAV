"""Run the unmodified official Video-Depth-Anything model and save raw maps."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch


DEFAULT_VDA_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/Video-Depth-Anything"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vda_root", type=Path, default=DEFAULT_VDA_ROOT)
    parser.add_argument("--input_video", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--encoder", choices=("vits", "vitl"), default="vits")
    parser.add_argument("--input_size", type=int, default=518)
    parser.add_argument("--max_res", type=int, default=1280)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.vda_root))

    from utils.dc_utils import read_video_frames
    from video_depth_anything.video_depth import VideoDepthAnything

    configs = {
        "vits": {
            "encoder": "vits",
            "features": 64,
            "out_channels": [48, 96, 192, 384],
        },
        "vitl": {
            "encoder": "vitl",
            "features": 256,
            "out_channels": [256, 512, 1024, 1024],
        },
    }
    model = VideoDepthAnything(**configs[args.encoder])
    checkpoint = args.vda_root / "checkpoints" / (
        f"video_depth_anything_{args.encoder}.pth"
    )
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"), strict=True)
    model.cuda().eval()

    frames, fps = read_video_frames(
        str(args.input_video), -1, target_fps=-1, max_res=args.max_res
    )
    predictions, _ = model.infer_video_depth(
        frames,
        fps,
        input_size=args.input_size,
        device="cuda",
        fp32=False,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, prediction in enumerate(predictions):
        np.save(args.output_dir / f"frame_{index}.npy", prediction.astype(np.float32))
    print(f"Wrote {len(predictions)} predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
