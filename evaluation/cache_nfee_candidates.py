"""Cache matched RGB-DINO and PPS near-field epipolar candidate features."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from probe_nfee_margin import extract, load_model, sample


OFFSETS = (-32.0, -16.0, -8.0, 0.0, 8.0, 16.0, 32.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ppsnet_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=2)
    return parser.parse_args()


def candidates(feature: torch.Tensor, disparity: torch.Tensor,
               native_width: int) -> tuple[torch.Tensor, torch.Tensor]:
    height, width = feature.shape[-2:]
    y, x = torch.meshgrid(
        torch.arange(height, device="cuda", dtype=torch.float32),
        torch.arange(width, device="cuda", dtype=torch.float32),
        indexing="ij",
    )
    sampled, valid = [], []
    for offset in OFFSETS:
        coordinate = x - disparity - offset * (518.0 / native_width / 14.0)
        sampled.append(sample(feature, coordinate, y).permute(1, 2, 0))
        valid.append((coordinate >= 0) & (coordinate <= width - 1))
    return torch.stack(sampled, dim=2), torch.stack(valid).all(dim=0)


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    model = load_model(args.ppsnet_root, args.checkpoint)
    sys.path.insert(0, str(args.ppsnet_root))
    from utils.optical_flow_funs import get_camera_pixel_directions

    intrinsics = torch.eye(3, device="cuda")[None]
    directions = get_camera_pixel_directions(
        (518, 518), intrinsics, normalized_intrinsics=True
    )
    light_position = torch.zeros((1, 3), device="cuda")
    light_direction = torch.tensor([[0.0, 0.0, 1.0]], device="cuda")
    mu = torch.zeros(1, device="cuda")

    for clip in args.clips:
        dataset, keyframe = clip.lower().split("k")
        root = (
            args.data_root / f"dataset_{int(dataset[1:])}"
            / f"keyframe_{int(keyframe)}" / "data"
        )
        left_paths = sorted((root / "left_rectified").glob("*.png"))
        right_paths = sorted((root / "right_rectified").glob("*.png"))
        target_paths = sorted((root / "disparity").glob("*.png"))
        output = args.output_root / clip
        output.mkdir(parents=True, exist_ok=True)
        for index, target_path in enumerate(target_paths[:args.max_frames]):
            left_image = cv2.cvtColor(cv2.imread(str(left_paths[index])), cv2.COLOR_BGR2RGB)
            right_image = cv2.cvtColor(cv2.imread(str(right_paths[index])), cv2.COLOR_BGR2RGB)
            target = cv2.imread(str(target_path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 128.0
            left_rgb, left_nf, _ = extract(
                model, left_image, directions, intrinsics,
                light_position, light_direction, mu,
            )
            right_rgb, right_nf, _ = extract(
                model, right_image, directions, intrinsics,
                light_position, light_direction, mu,
            )
            height, width = left_rgb[0].shape[-2:]
            target_grid = cv2.resize(target, (width, height), interpolation=cv2.INTER_NEAREST)
            disparity = torch.from_numpy(target_grid).float().cuda() * (
                518.0 / target.shape[1] / 14.0
            )
            right_rgb_candidates, support = candidates(
                right_rgb[0], disparity, target.shape[1]
            )
            right_nf_candidates, _ = candidates(
                right_nf[0], disparity, target.shape[1]
            )
            valid = support & (disparity > 0)
            left_rgb_points = left_rgb[0][0].permute(1, 2, 0)[valid]
            left_nf_points = left_nf[0][0].permute(1, 2, 0)[valid]
            np.savez(
                output / f"candidates_{index:05d}.npz",
                rgb_left=left_rgb_points.half().cpu().numpy(),
                rgb_right=right_rgb_candidates[valid].half().cpu().numpy(),
                nearfield_left=left_nf_points.half().cpu().numpy(),
                nearfield_right=right_nf_candidates[valid].half().cpu().numpy(),
                offsets=np.asarray(OFFSETS, dtype=np.float32),
            )
        print(clip, min(args.max_frames, len(target_paths)), flush=True)


if __name__ == "__main__":
    main()
