"""Run Depth Anything 3 as a relative inverse-depth video prior.

The script supports either joint multi-frame inference or independent
single-frame inference.  Keeping both modes makes temporal consistency a
falsifiable property of DA3's multi-view reasoning rather than an assumed
benefit of using a newer foundation model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--model", default="depth-anything/DA3-BASE")
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--process_res", type=int, default=504)
    parser.add_argument(
        "--mode",
        choices=("joint", "independent"),
        default="joint",
        help="Infer the whole clip jointly or infer each frame separately.",
    )
    return parser.parse_args()


def save_prediction(output_dir: Path, index: int, depth, confidence) -> None:
    depth = np.asarray(depth, dtype=np.float32)
    inverse_depth = 1.0 / np.maximum(depth, 1e-6)
    np.save(output_dir / f"frame_{index:05d}.npy", inverse_depth)
    if confidence is not None:
        np.save(
            output_dir / f"confidence_{index:05d}.npy",
            np.asarray(confidence, dtype=np.float32),
        )


def main() -> None:
    args = parse_args()
    from depth_anything_3.api import DepthAnything3

    image_paths = sorted(args.image_dir.glob("*.png"))[: args.max_frames]
    if not image_paths:
        raise RuntimeError(f"No PNG images found in {args.image_dir}")

    model = DepthAnything3.from_pretrained(args.model)
    model = model.to(device=torch.device("cuda")).eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "joint":
        prediction = model.inference(
            [str(path) for path in image_paths],
            process_res=args.process_res,
            ref_view_strategy="saddle_balanced",
        )
        for index in range(len(image_paths)):
            confidence = (
                None if prediction.conf is None else prediction.conf[index]
            )
            save_prediction(
                args.output_dir, index, prediction.depth[index], confidence
            )
    else:
        for index, image_path in enumerate(image_paths):
            prediction = model.inference(
                [str(image_path)],
                process_res=args.process_res,
                ref_view_strategy="first",
            )
            confidence = None if prediction.conf is None else prediction.conf[0]
            save_prediction(
                args.output_dir, index, prediction.depth[0], confidence
            )
            print(f"{index + 1}/{len(image_paths)} {image_path.name}")


if __name__ == "__main__":
    main()
