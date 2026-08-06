"""Probe candidate-wise epipolar margins of PPSNet near-field features."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


OFFSETS = (-32.0, -16.0, -8.0, -4.0, 0.0, 4.0, 8.0, 16.0, 32.0)
CORRECT_INDEX = OFFSETS.index(0.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ppsnet_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=2)
    return parser.parse_args()


def load_model(root: Path, checkpoint_path: Path):
    sys.path.insert(0, str(root))
    from modules.PPSNet import PPSNet_Backbone

    model = PPSNet_Backbone(
        {
            "encoder": "vits",
            "features": 64,
            "out_channels": [48, 96, 192, 384],
            "use_bn": False,
            "use_clstoken": False,
        }
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = {
        name[7:] if name.startswith("module.") else name: value
        for name, value in checkpoint["student_state_dict"].items()
    }
    model.load_state_dict(state, strict=True)
    return model.cuda().eval()


def extract(model, image: np.ndarray, directions, intrinsics,
            light_position, light_direction, mu):
    tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
    tensor = tensor.float().cuda()[None] / 255.0
    tensor = F.interpolate(tensor, size=(518, 518), mode="bilinear", align_corners=False)
    disparity, rgb_features, nearfield_features = model(
        tensor, directions, light_position, light_direction, mu, intrinsics
    )

    def grids(feature_list):
        output = []
        for tokens, _ in feature_list:
            side = int(round(tokens.shape[1] ** 0.5))
            output.append(tokens.reshape(1, side, side, -1).permute(0, 3, 1, 2))
        return output

    log_disparity = torch.log(disparity.clamp_min(1e-4))
    center = log_disparity.median()
    scale = (log_disparity - center).abs().median().clamp_min(1e-4)
    normalized = (log_disparity - center) / scale
    sobel_x = normalized.new_tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
    ).view(1, 1, 3, 3) / 8.0
    sobel_y = sobel_x.transpose(-1, -2)
    laplace = normalized.new_tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]
    ).view(1, 1, 3, 3)
    surface = torch.cat(
        (
            F.conv2d(normalized, sobel_x, padding=1),
            F.conv2d(normalized, sobel_y, padding=1),
            F.conv2d(normalized, laplace, padding=1),
        ),
        dim=1,
    )
    surface = F.interpolate(surface, size=(37, 37), mode="bilinear", align_corners=False)
    return grids(rgb_features), grids(nearfield_features), surface


def sample(feature: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    height, width = feature.shape[-2:]
    grid = torch.stack(
        (2.0 * x / max(width - 1, 1) - 1.0,
         2.0 * y / max(height - 1, 1) - 1.0),
        dim=-1,
    )[None]
    return F.grid_sample(feature, grid, mode="bilinear", padding_mode="zeros",
                         align_corners=True)[0]


def candidate_scores(left: torch.Tensor, right: torch.Tensor,
                     disparity_native: np.ndarray, native_width: int):
    left = F.normalize(left.float(), dim=1)[0]
    right = F.normalize(right.float(), dim=1)
    height, width = left.shape[-2:]
    disparity = cv2.resize(
        disparity_native, (width, height), interpolation=cv2.INTER_NEAREST
    )
    disparity = torch.from_numpy(disparity).float().cuda() * (518.0 / native_width / 14.0)
    y, x = torch.meshgrid(
        torch.arange(height, device="cuda", dtype=torch.float32),
        torch.arange(width, device="cuda", dtype=torch.float32),
        indexing="ij",
    )
    scores = []
    validity = []
    for offset in OFFSETS:
        coordinate = x - disparity - offset * (518.0 / native_width / 14.0)
        sampled = sample(right, coordinate, y)
        scores.append((left * sampled).sum(dim=0))
        validity.append((coordinate >= 0) & (coordinate <= width - 1))
    return torch.stack(scores), torch.stack(validity), disparity


def add(stats: dict, representation: str, stratum: str, valid: torch.Tensor,
        scores: torch.Tensor) -> None:
    if not valid.any():
        return
    positive_indices = [index for index, offset in enumerate(OFFSETS) if abs(offset) <= 4]
    wrong_indices = [index for index, offset in enumerate(OFFSETS) if abs(offset) >= 8]
    positive = scores[positive_indices].max(dim=0).values
    wrong = scores[wrong_indices].max(dim=0).values
    margin = positive - wrong
    top1 = torch.isin(
        scores.argmax(dim=0),
        torch.tensor(positive_indices, device=scores.device),
    )
    row = stats[f"{representation}/{stratum}"]
    row["pixels"] += int(valid.sum())
    row["margin_sum"] += float(margin[valid].sum())
    row["top1"] += int(top1[valid].sum())


def finish(stats: dict) -> dict:
    return {
        name: {
            "pixels": row["pixels"],
            "mean_margin": row["margin_sum"] / row["pixels"],
            "top1_pct": 100.0 * row["top1"] / row["pixels"],
        }
        for name, row in stats.items()
    }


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
    stats = defaultdict(lambda: defaultdict(float))
    per_clip = {}

    for clip in args.clips:
        clip_stats = defaultdict(lambda: defaultdict(float))
        dataset, keyframe = clip.lower().split("k")
        root = (
            args.data_root / f"dataset_{int(dataset[1:])}"
            / f"keyframe_{int(keyframe)}" / "data"
        )
        left_paths = sorted((root / "left_rectified").glob("*.png"))
        right_paths = sorted((root / "right_rectified").glob("*.png"))
        target_paths = sorted((root / "disparity").glob("*.png"))
        for index, target_path in enumerate(target_paths[:args.max_frames]):
            left_image = cv2.cvtColor(cv2.imread(str(left_paths[index])), cv2.COLOR_BGR2RGB)
            right_image = cv2.cvtColor(cv2.imread(str(right_paths[index])), cv2.COLOR_BGR2RGB)
            target = cv2.imread(str(target_path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 128.0
            left_rgb, left_nf, left_surface = extract(
                model, left_image, directions, intrinsics,
                light_position, light_direction, mu,
            )
            right_rgb, right_nf, right_surface = extract(
                model, right_image, directions, intrinsics,
                light_position, light_direction, mu,
            )
            layer_scores = []
            for layer, (left_rgb_layer, right_rgb_layer, left_nf_layer, right_nf_layer) in enumerate(
                zip(left_rgb, right_rgb, left_nf, right_nf)
            ):
                rgb_scores, candidate_valid, disparity = candidate_scores(
                    left_rgb_layer, right_rgb_layer, target, target.shape[1]
                )
                nf_scores, _, _ = candidate_scores(
                    left_nf_layer, right_nf_layer, target, target.shape[1]
                )
                shuffled_scores, _, _ = candidate_scores(
                    left_nf_layer, torch.roll(right_nf_layer, shifts=7, dims=-1),
                    target, target.shape[1],
                )
                layer_scores.extend((
                    (f"rgb_dino_l{layer}", rgb_scores),
                    (f"nearfield_l{layer}", nf_scores),
                    (f"nearfield_spatial_shuffle_l{layer}", shuffled_scores),
                ))
            surface_scores, _, _ = candidate_scores(
                left_surface, right_surface, target, target.shape[1]
            )
            layer_scores.append(("pps_surface", surface_scores))
            feature_shape = disparity.shape[::-1]
            gray = cv2.cvtColor(left_image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            gray = cv2.resize(gray, feature_shape, interpolation=cv2.INTER_AREA)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            texture = torch.from_numpy(np.sqrt(gx * gx + gy * gy)).cuda()
            saturation = cv2.resize(
                (left_image.max(axis=2) >= 250).astype(np.uint8),
                feature_shape, interpolation=cv2.INTER_NEAREST,
            )
            saturation = torch.from_numpy(saturation.astype(bool)).cuda()
            target_valid = torch.from_numpy(
                cv2.resize((target > 0).astype(np.uint8), feature_shape,
                           interpolation=cv2.INTER_NEAREST).astype(bool)
            ).cuda()
            valid = target_valid & candidate_valid.all(dim=0)
            strata = {
                "all": valid,
                "low_texture": valid & (texture <= torch.quantile(texture[valid], 0.25)),
                "saturated": valid & saturation,
                "large_disparity": valid & (disparity >= torch.quantile(disparity[valid], 0.75)),
            }
            for representation, scores in layer_scores:
                for stratum, mask in strata.items():
                    add(stats, representation, stratum, mask, scores)
                    add(clip_stats, representation, stratum, mask, scores)
        per_clip[clip] = finish(clip_stats)
        print(clip, json.dumps(per_clip[clip]), flush=True)

    result = {"offsets_native_px": OFFSETS, "aggregate": finish(stats), "per_clip": per_clip}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["aggregate"], indent=2))


if __name__ == "__main__":
    main()
