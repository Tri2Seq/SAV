"""Predict SCARED disparity with the Metric Anything depth-map student."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--model_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def load_image(path: Path, device: torch.device) -> torch.Tensor:
    image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(np.ascontiguousarray(image)).to(
        device=device, dtype=torch.float32
    )
    tensor = tensor.permute(2, 0, 1).div_(255.0)
    mean = tensor.new_tensor((0.485, 0.456, 0.406))[:, None, None]
    std = tensor.new_tensor((0.229, 0.224, 0.225))[:, None, None]
    return tensor.sub_(mean).div_(std).unsqueeze(0)


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.model_root))
    from depth_model import DEFAULT_CONFIG, MetricAnythingDepthMap

    device = torch.device("cuda")
    previous_cwd = Path.cwd()
    os.chdir(args.model_root)
    model = MetricAnythingDepthMap.from_pretrained(
        args.checkpoint.resolve(),
        model_kwargs={"config": DEFAULT_CONFIG, "device": device},
    ).eval()
    os.chdir(previous_cwd)

    for clip in args.clips:
        clip_dir = args.data_root / clip
        calibration = json.loads((clip_dir / "stereo_calib.json").read_text())
        f_px = float(calibration["P1"]["data"][0])
        depth_to_disparity = -float(calibration["P2"]["data"][3])
        image_paths = sorted(
            (clip_dir / "data/left_rectified").glob("*.png")
        )[: args.max_frames]
        output_dir = args.output_root / clip
        output_dir.mkdir(parents=True, exist_ok=True)
        elapsed = 0.0

        with torch.inference_mode():
            for index, image_path in enumerate(image_paths):
                image = load_image(image_path, device)
                torch.cuda.synchronize()
                start = time.perf_counter()
                depth_m = model.infer(image, f_px=f_px)["depth"]
                torch.cuda.synchronize()
                elapsed += time.perf_counter() - start
                disparity = depth_to_disparity / (1000.0 * depth_m.clamp_min(1e-6))
                np.save(
                    output_dir / f"disparity_{index:05d}.npy",
                    disparity.cpu().numpy().astype(np.float32),
                )
                print(f"{clip} {index + 1}/{len(image_paths)}", flush=True)

        fps = len(image_paths) / elapsed
        (output_dir / "runtime.json").write_text(
            json.dumps(
                {"frames": len(image_paths), "seconds": elapsed, "fps": fps},
                indent=2,
            )
            + "\n"
        )
        print(f"{clip}: {fps:.2f} FPS", flush=True)


if __name__ == "__main__":
    main()
