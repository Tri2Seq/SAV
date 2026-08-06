"""Apply the source-trained spatial mixture gate to cached stereo predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from evaluate_fast_bida_selector import projection
from train_spatial_mixture_gate import SpatialMixtureGate, gradient_magnitude


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--promoted_dir", type=Path, required=True)
    parser.add_argument("--expert_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def gray(path: Path, device: torch.device) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    return torch.from_numpy(image).to(device)[None, None]


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    device = torch.device("cuda")
    model = SpatialMixtureGate().to(device).eval()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    data = args.keyframe_dir / "data"
    left_paths = sorted((data / "left_rectified").glob("*.png"))[: args.max_frames]
    right_paths = sorted((data / "right_rectified").glob("*.png"))[: args.max_frames]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, (left_path, right_path) in enumerate(zip(left_paths, right_paths)):
        name = f"disparity_{index:05d}.npy"
        promoted = torch.from_numpy(np.load(args.promoted_dir / name).astype(np.float32)).to(device)[None, None]
        expert = torch.from_numpy(np.load(args.expert_dir / name).astype(np.float32)).to(device)[None, None]
        left, right = gray(left_path, device), gray(right_path, device)
        width = promoted.shape[-1]
        photo = []
        for disparity in (promoted, expert):
            grid, visible, _ = projection(disparity[0, 0])
            warped = F.grid_sample(right, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
            photo.append((left - warped).abs() * visible[None, None])
        features = torch.cat(
            (
                promoted / width,
                expert / width,
                (promoted - expert).abs() / width,
                gradient_magnitude(promoted) / width,
                gradient_magnitude(expert) / width,
                left,
                photo[0],
                photo[1],
            ),
            dim=1,
        )
        weight = torch.sigmoid(model(features))
        output = promoted + weight * (expert - promoted)
        np.save(args.output_dir / name, output[0, 0].cpu().numpy().astype(np.float32))


if __name__ == "__main__":
    main()
