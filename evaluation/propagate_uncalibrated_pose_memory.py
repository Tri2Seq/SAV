"""Propagate disparity with RGB-estimated uncalibrated temporal motion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction_dir", type=Path, required=True)
    parser.add_argument("--pose_file", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--keyframe_dir", type=Path)
    parser.add_argument("--photometric_gate", action="store_true")
    parser.add_argument("--photometric_window", type=int, default=5)
    parser.add_argument("--photometric_margin", type=float, default=0.0)
    parser.add_argument("--rotation_only", action="store_true")
    parser.add_argument("--invert_pose", action="store_true")
    parser.add_argument("--innovation_scale", type=float, default=0.05)
    parser.add_argument("--min_delta", type=float, default=0.0)
    parser.add_argument("--max_delta", type=float, default=4.0)
    parser.add_argument("--residual_sigma", type=float, default=0.0)
    return parser.parse_args()


def render(
    disparity: np.ndarray, transform: np.ndarray, intrinsics: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    height, width = disparity.shape
    yy, xx = np.mgrid[:height, :width]
    valid = np.isfinite(disparity) & (disparity > 1e-3)
    pixels = np.stack((xx[valid], yy[valid], np.ones(valid.sum())), axis=1)
    points = (pixels @ np.linalg.inv(intrinsics).T) / disparity[valid, None]
    target = points @ transform[:3, :3].T + transform[:3, 3]
    projected = target @ intrinsics.T
    u = projected[:, 0] / projected[:, 2]
    v = projected[:, 1] / projected[:, 2]
    finite = np.isfinite(u) & np.isfinite(v) & (target[:, 2] > 1e-6)
    u0 = np.floor(np.where(finite, u, -1)).astype(np.int64)
    v0 = np.floor(np.where(finite, v, -1)).astype(np.int64)
    zbuffer = np.full((height, width), np.inf, dtype=np.float64)
    for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
        ui, vi = u0 + du, v0 + dv
        inside = finite & (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
        np.minimum.at(zbuffer, (vi[inside], ui[inside]), target[inside, 2])
    mask = np.isfinite(zbuffer)
    propagated = np.zeros_like(disparity)
    propagated[mask] = 1.0 / zbuffer[mask]
    return propagated, mask


def photometric_cost(
    left: np.ndarray,
    right: np.ndarray,
    disparity: np.ndarray,
    window: int,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = disparity.shape
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    source_x = xx - disparity.astype(np.float32)
    warped = cv2.remap(
        right,
        source_x,
        yy,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    residual = np.abs(left.astype(np.float32) - warped.astype(np.float32))
    cost = cv2.boxFilter(
        residual, -1, (window, window), normalize=True,
        borderType=cv2.BORDER_REFLECT,
    )
    return cost, (source_x >= window // 2) & (source_x < width - window // 2)


def main() -> None:
    args = parse_args()
    data = np.load(args.pose_file)
    steps = data["steps"]
    cameras = data["intrinsics"]
    pose_valid = data["valid"]
    source_indices = (
        data["source_indices"]
        if "source_indices" in data
        else np.maximum(0, np.arange(len(steps)) - 1)
    )
    paths = sorted(args.prediction_dir.glob("disparity_*.npy"))[: len(steps)]
    if args.photometric_gate and args.keyframe_dir is None:
        raise ValueError("--keyframe_dir is required with --photometric_gate")
    if args.photometric_gate:
        left_paths = sorted(
            (args.keyframe_dir / "data/left_rectified").glob("*.png")
        )[: len(paths)]
        right_paths = sorted(
            (args.keyframe_dir / "data/right_rectified").glob("*.png")
        )[: len(paths)]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    coverages = []
    accepted = []
    for index, path in enumerate(paths):
        current = np.load(path).astype(np.float32).squeeze()
        if index == 0 or not pose_valid[index]:
            output = current
            coverage = 0.0
        else:
            previous = np.load(paths[source_indices[index]]).astype(np.float32).squeeze()
            native_height, native_width = current.shape
            net_height, net_width = data["network_size"]
            camera = cameras[index].copy()
            camera[0] *= native_width / net_width
            camera[1] *= native_height / net_height
            transform = steps[index].copy()
            if args.invert_pose:
                transform = np.linalg.inv(transform)
            if args.rotation_only:
                transform[:3, 3] = 0
            propagated, mask = render(previous, transform, camera)
            delta = propagated - current
            mask &= (np.abs(delta) >= args.min_delta) & (np.abs(delta) <= args.max_delta)
            if args.photometric_gate:
                left = cv2.imread(str(left_paths[index]), cv2.IMREAD_GRAYSCALE)
                right = cv2.imread(str(right_paths[index]), cv2.IMREAD_GRAYSCALE)
                if left.shape != current.shape:
                    left = cv2.resize(left, current.shape[::-1])
                    right = cv2.resize(right, current.shape[::-1])
                current_cost, current_visible = photometric_cost(
                    left, right, current, args.photometric_window
                )
                candidate_cost, candidate_visible = photometric_cost(
                    left, right, propagated, args.photometric_window
                )
                mask &= current_visible & candidate_visible
                mask &= candidate_cost + args.photometric_margin < current_cost
            if args.residual_sigma > 0:
                numerator = cv2.GaussianBlur(
                    np.where(mask, delta, 0.0), (0, 0), args.residual_sigma
                )
                denominator = cv2.GaussianBlur(
                    mask.astype(np.float32), (0, 0), args.residual_sigma
                )
                delta = numerator / np.maximum(denominator, 1e-6)
                mask &= denominator > 0.25
            output = current.copy()
            output[mask] += args.innovation_scale * delta[mask]
            coverage = float(mask.mean())
        np.save(args.output_dir / path.name, output.astype(np.float32))
        coverages.append(coverage)
        accepted.append(bool(pose_valid[index]))
        print(f"{index:04d} coverage={coverage:.4f}", flush=True)
    metadata = {
        "input_contract": "stereo RGB video only; no calibration or recorded pose",
        "pose_file": str(args.pose_file),
        "innovation_scale": args.innovation_scale,
        "min_delta": args.min_delta,
        "max_delta": args.max_delta,
        "residual_sigma": args.residual_sigma,
        "photometric_gate": args.photometric_gate,
        "photometric_window": args.photometric_window,
        "photometric_margin": args.photometric_margin,
        "rotation_only": args.rotation_only,
        "invert_pose": args.invert_pose,
        "mean_coverage": float(np.mean(coverages)),
        "accepted_pose_fraction": float(np.mean(accepted)),
    }
    (args.output_dir / "uncalibrated_pose_memory.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
