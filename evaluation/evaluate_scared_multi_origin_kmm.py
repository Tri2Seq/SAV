"""Matched-target multi-origin KMM diagnostic for calibrated SCARED clips."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from evaluate_fast_bida_selector import (
    grayscale,
    load_image,
    projection as stereo_projection,
    window_mask,
    zncc_cost,
)
from evaluate_video_prior import numeric_key
from kmm_triton import render_zbuffer
from propagate_scared_kinematic_memory import load_poses, matrix, transform


SCARED_DISPARITY_SCALE = 128.0
HORIZONS = (25, 100, 250, 500)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--raw_keyframe_dir", type=Path, required=True)
    parser.add_argument("--prediction_dir", type=Path, required=True)
    parser.add_argument("--photometric_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, required=True)
    return parser.parse_args()


def load_disparity(path: Path) -> np.ndarray:
    return np.load(path).astype(np.float32).squeeze()


def metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    depth_to_disparity: float,
    region: np.ndarray | None = None,
) -> dict[str, float | int]:
    target_valid = target > 0
    if region is not None:
        target_valid &= region
    prediction_valid = np.isfinite(prediction) & (prediction > 0)
    valid = target_valid & prediction_valid
    denominator = int(target_valid.sum())
    valid_count = int(valid.sum())
    if denominator == 0:
        return {
            "target_pixels": 0,
            "valid_pixels": 0,
            "prediction_coverage_pct": 0.0,
            "epe_px": float("nan"),
            "bad2_pct": float("nan"),
            "mae_mm": float("nan"),
        }
    disparity_error = np.abs(prediction[valid] - target[valid])
    target_depth = depth_to_disparity / target[valid]
    prediction_depth = depth_to_disparity / prediction[valid]
    return {
        "target_pixels": denominator,
        "valid_pixels": valid_count,
        "prediction_coverage_pct": 100.0 * valid_count / denominator,
        "epe_px": float(disparity_error.mean()),
        "bad2_pct": float((disparity_error > 2.0).mean() * 100.0),
        "mae_mm": float(np.abs(prediction_depth - target_depth).mean()),
    }


def main() -> None:
    args = parse_args()
    calibration = json.loads(
        (args.keyframe_dir / "stereo_calib.json").read_text()
    )
    projection = matrix(calibration, "P1")
    rectification = matrix(calibration, "R1")
    focal = projection[0, 0]
    cx, cy = projection[0, 2], projection[1, 2]
    depth_to_disparity = -matrix(calibration, "P2")[0, 3]
    rectification_pose = np.eye(4, dtype=np.float64)
    rectification_pose[:3, :3] = rectification

    gt_paths = sorted(
        (args.keyframe_dir / "data/disparity").glob("*.png"),
        key=numeric_key,
    )[: args.max_frames]
    photometric_dir = args.photometric_dir or args.keyframe_dir
    left_paths = {
        numeric_key(path): path
        for path in (
            photometric_dir / "data/left_rectified"
        ).glob("*.png")
    }
    right_paths = {
        numeric_key(path): path
        for path in (
            photometric_dir / "data/right_rectified"
        ).glob("*.png")
    }
    poses = load_poses(
        args.raw_keyframe_dir / "data/frame_data.tar.gz",
        len(gt_paths),
    )
    targets = range(500, len(gt_paths), 25)
    pairs_by_origin: dict[int, list[tuple[int, int]]] = {}
    for target in targets:
        for horizon in HORIZONS:
            origin = target - horizon
            pairs_by_origin.setdefault(origin, []).append((target, horizon))

    def load_gt(index: int) -> np.ndarray:
        return (
            cv2.imread(str(gt_paths[index]), cv2.IMREAD_UNCHANGED).astype(
                np.float32
            )
            / SCARED_DISPARITY_SCALE
        )

    def lift(index: int) -> tuple[torch.Tensor, np.ndarray]:
        disparity = load_disparity(
            args.prediction_dir / f"disparity_{index:05d}.npy"
        )
        height, width = disparity.shape
        yy, xx = np.mgrid[:height, :width]
        valid = np.isfinite(disparity) & (disparity > 0)
        depth = depth_to_disparity / disparity[valid]
        points_rectified = np.stack(
            [
                (xx[valid] - cx) * depth / focal,
                (yy[valid] - cy) * depth / focal,
                depth,
            ],
            axis=1,
        )
        anchor_to_keyframe = (
            np.linalg.inv(poses[index]) @ np.linalg.inv(rectification_pose)
        )
        points = transform(points_rectified, anchor_to_keyframe)
        return torch.as_tensor(
            points, dtype=torch.float32, device="cuda"
        ), disparity

    def render(
        points: torch.Tensor,
        fallback: np.ndarray,
        target_index: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        current_pose = torch.as_tensor(
            rectification_pose @ poses[target_index],
            dtype=torch.float32,
            device="cuda",
        )
        points_current = (
            points @ current_pose[:3, :3].T + current_pose[:3, 3]
        )
        height, width = fallback.shape
        zbuffer = render_zbuffer(
            points_current, height, width, focal, cx, cy
        )
        propagated = torch.isfinite(zbuffer)
        output = torch.as_tensor(fallback, device="cuda").clone()
        output[propagated] = depth_to_disparity / zbuffer[propagated]
        return output.cpu().numpy(), propagated.cpu().numpy()

    def zncc_candidate(
        left_gray: torch.Tensor,
        right_gray: torch.Tensor,
        disparity: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        disparity_tensor = torch.as_tensor(disparity, device="cuda")
        grid, visible, projected_x = stereo_projection(disparity_tensor)
        warped_right = F.grid_sample(
            right_gray[None],
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )[0]
        valid = window_mask(visible, projected_x, 5)
        cost, reliable = zncc_cost(left_gray, warped_right, valid, 5)
        return cost, valid & reliable

    raw_zncc_cache: dict[int, float] = {}

    def raw_zncc_cost(index: int, disparity: np.ndarray) -> float:
        if index not in raw_zncc_cache:
            left_gray = grayscale(load_image(left_paths[index]))
            right_gray = grayscale(load_image(right_paths[index]))
            cost, valid = zncc_candidate(
                left_gray, right_gray, disparity
            )
            raw_zncc_cache[index] = float(cost[valid].median())
        return raw_zncc_cache[index]

    frame0_points, frame0_prediction = lift(0)
    frame0_anchor_zncc = raw_zncc_cost(0, frame0_prediction)
    target_cache: dict[int, dict] = {}
    origin_self_cache: dict[int, dict] = {}
    skipped_targets = set()
    rows = []
    for origin, origin_pairs in sorted(pairs_by_origin.items()):
        origin_points, origin_prediction = lift(origin)
        if origin not in origin_self_cache:
            origin_self_cache[origin] = metrics(
                origin_prediction,
                load_gt(origin),
                depth_to_disparity,
            )
        origin_anchor_zncc = raw_zncc_cost(origin, origin_prediction)
        for target, horizon in origin_pairs:
            if target not in target_cache:
                target_gt = load_gt(target)
                if not (target_gt > 0).any():
                    target_cache[target] = None
                    skipped_targets.add(target)
                    continue
                target_prediction = load_disparity(
                    args.prediction_dir / f"disparity_{target:05d}.npy"
                )
                fixed_output, fixed_region = render(
                    frame0_points, frame0_prediction, target
                )
                fixed_current_output = target_prediction.copy()
                fixed_current_output[fixed_region] = fixed_output[fixed_region]
                target_cache[target] = {
                    "gt": target_gt,
                    "prediction": target_prediction,
                    "raw_target": metrics(
                        target_prediction, target_gt, depth_to_disparity
                    ),
                    "fixed_frame0": metrics(
                        fixed_output, target_gt, depth_to_disparity
                    ),
                    "fixed_zbuffer_coverage_pct": float(
                        100.0
                        * (fixed_region & (target_gt > 0)).sum()
                        / max(1, (target_gt > 0).sum())
                    ),
                    "fixed_current_fallback": metrics(
                        fixed_current_output, target_gt, depth_to_disparity
                    ),
                }
            cached = target_cache[target]
            if cached is None:
                continue
            target_gt = cached["gt"]
            fresh_output, fresh_region = render(
                origin_points, origin_prediction, target
            )
            fresh_current_output = cached["prediction"].copy()
            fresh_current_output[fresh_region] = fresh_output[fresh_region]
            gt_valid = target_gt > 0
            rows.append(
                {
                    "origin": origin,
                    "target": target,
                    "horizon": horizon,
                    "origin_self": origin_self_cache[origin],
                    "frame0_anchor_zncc_w5": frame0_anchor_zncc,
                    "origin_anchor_zncc_w5": origin_anchor_zncc,
                    "accept_origin_anchor_zncc_w5": (
                        origin_anchor_zncc < frame0_anchor_zncc
                    ),
                    "fresh_kmm": metrics(
                        fresh_output, target_gt, depth_to_disparity
                    ),
                    "fresh_current_fallback": metrics(
                        fresh_current_output, target_gt, depth_to_disparity
                    ),
                    "fresh_propagated": metrics(
                        fresh_output,
                        target_gt,
                        depth_to_disparity,
                        fresh_region,
                    ),
                    "fresh_fallback": metrics(
                        fresh_output,
                        target_gt,
                        depth_to_disparity,
                        ~fresh_region,
                    ),
                    "fresh_zbuffer_coverage_pct": float(
                        100.0
                        * (fresh_region & gt_valid).sum()
                        / max(1, gt_valid.sum())
                    ),
                    "fixed_frame0": cached["fixed_frame0"],
                    "fixed_current_fallback": cached[
                        "fixed_current_fallback"
                    ],
                    "fixed_zbuffer_coverage_pct": cached[
                        "fixed_zbuffer_coverage_pct"
                    ],
                    "raw_target": cached["raw_target"],
                    "origin_hold": metrics(
                        origin_prediction, target_gt, depth_to_disparity
                    ),
                }
            )

    output = {
        "dataset_id": args.keyframe_dir.parent.name,
        "keyframe_id": args.keyframe_dir.name,
        "num_frames": len(gt_paths),
        "target_rule": "all t = 500 + 25k with t < sequence length",
        "horizons": list(HORIZONS),
        "num_pairs": len(rows),
        "skipped_targets_without_gt": sorted(skipped_targets),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({k: v for k, v in output.items() if k != "rows"}))


if __name__ == "__main__":
    main()
