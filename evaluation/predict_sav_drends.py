"""Run StereoAnyVideo on one continuous rectified DRENDS stereo sequence."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence_root", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/StereoAnyVideo_MIX.pth"),
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--vda_lora_rank", type=int, default=0)
    parser.add_argument("--vda_lora_alpha", type=float, default=16.0)
    parser.add_argument("--dichromatic_correlation", action="store_true")
    parser.add_argument("--radiometric_transport_gate", action="store_true")
    parser.add_argument(
        "--candidate_radiometric_transport",
        action="store_true",
    )
    return parser.parse_args()


def load_video(sequence_root: Path) -> torch.Tensor:
    left_paths = sorted((sequence_root / "rect_left").glob("*.png"))
    right_paths = sorted((sequence_root / "rect_right").glob("*.png"))
    if not left_paths or len(left_paths) != len(right_paths):
        raise RuntimeError(
            f"Rectified pair count mismatch: left={len(left_paths)} "
            f"right={len(right_paths)}"
        )
    frames = []
    for left_path, right_path in zip(left_paths, right_paths):
        pair = []
        for path in (left_path, right_path):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise IOError(f"Could not read {path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pair.append(
                torch.from_numpy(np.ascontiguousarray(image))
                .permute(2, 0, 1)
                .float()
            )
        frames.append(torch.stack(pair))
    return torch.stack(frames)


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from stereoanyvideo.models.stereoanyvideo_model import StereoAnyVideoModel

    video = load_video(args.sequence_root)
    num_frames, _, _, native_height, native_width = video.shape
    input_width = round(native_width * args.input_height / native_height)
    resized = F.interpolate(
        video.flatten(0, 1),
        size=(args.input_height, input_width),
        mode="bilinear",
        align_corners=False,
    ).unflatten(0, (num_frames, 2))

    model = StereoAnyVideoModel(
        model_weights=str(args.checkpoint),
        vda_lora_rank=args.vda_lora_rank,
        vda_lora_alpha=args.vda_lora_alpha,
        dichromatic_correlation=args.dichromatic_correlation,
        radiometric_transport_gate=args.radiometric_transport_gate,
        candidate_radiometric_transport=args.candidate_radiometric_transport,
    )
    model.eval()
    with torch.inference_mode():
        disparity = model(
            {"stereo_video": resized}, iters=args.iters
        )["disparity"].float()
    if disparity.shape[0] != num_frames:
        raise RuntimeError(
            f"StereoAnyVideo returned {disparity.shape[0]} predictions for "
            f"{num_frames} frames"
        )

    disparity_native = F.interpolate(
        disparity,
        size=(native_height, native_width),
        mode="bilinear",
        align_corners=False,
    )
    disparity_native *= native_width / input_width

    calibration = json.loads(args.calibration.read_text())
    focal_px = float(calibration["left_P"][0][0])
    baseline_mm = (
        -float(calibration["right_P"][0][3]) / focal_px * 1000.0
    )
    depth = focal_px * baseline_mm / disparity_native.clamp(min=1e-6)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, (disp, dep) in enumerate(zip(disparity_native, depth)):
        np.save(
            args.output_dir / f"disparity_{index:05d}.npy",
            disp.squeeze().numpy().astype(np.float32),
        )
        np.save(
            args.output_dir / f"depth_{index:05d}.npy",
            dep.squeeze().numpy().astype(np.float32),
        )
    metadata = {
        "model": "StereoAnyVideo_MIX",
        "num_frames": num_frames,
        "input_size": [input_width, args.input_height],
        "output_size": [native_width, native_height],
        "focal_px": focal_px,
        "baseline_mm": baseline_mm,
        "iters": args.iters,
    }
    (args.output_dir / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {num_frames} metric predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
