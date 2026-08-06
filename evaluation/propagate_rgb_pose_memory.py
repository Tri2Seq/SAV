"""Propagate stereo disparity with camera motion estimated only from RGB pointmaps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction_dir", type=Path, required=True)
    parser.add_argument("--slam3r_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--anchor_stride", type=int, default=0)
    parser.add_argument("--innovation_scale", type=float, default=1.0)
    return parser.parse_args()


def infer_intrinsics(local_points: np.ndarray) -> np.ndarray:
    estimates = []
    height, width = local_points.shape[1:3]
    yy, xx = np.mgrid[:height, :width]
    for points in local_points:
        z = points[..., 2]
        valid = np.isfinite(points).all(axis=-1) & (z > 1e-6)
        if valid.sum() < 1000:
            continue
        xz = points[..., 0][valid] / z[valid]
        yz = points[..., 1][valid] / z[valid]
        ax = np.stack((xz, np.ones_like(xz)), axis=1)
        ay = np.stack((yz, np.ones_like(yz)), axis=1)
        fx, cx = np.linalg.lstsq(ax[::8], xx[valid][::8], rcond=None)[0]
        fy, cy = np.linalg.lstsq(ay[::8], yy[valid][::8], rcond=None)[0]
        estimates.append((fx, fy, cx, cy))
    if not estimates:
        raise RuntimeError("SLAM3R local pointmaps contain no valid geometry")
    fx, fy, cx, cy = np.median(np.asarray(estimates), axis=0)
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def estimate_poses(
    world_points: np.ndarray,
    confidence: np.ndarray,
    intrinsics: np.ndarray,
) -> tuple[list[np.ndarray], list[dict]]:
    height, width = world_points.shape[1:3]
    yy, xx = np.mgrid[:height, :width]
    pixels = np.stack((xx, yy), axis=-1).reshape(-1, 2).astype(np.float64)
    poses = []
    diagnostics = []
    for points_map, confidence_map in zip(world_points, confidence):
        points = points_map.reshape(-1, 3).astype(np.float64)
        scores = confidence_map.reshape(-1)
        valid = np.isfinite(points).all(axis=1) & np.isfinite(scores)
        threshold = np.percentile(scores[valid], 50)
        indices = np.flatnonzero(valid & (scores >= threshold))[::8]
        ok, rotation, translation, inliers = cv2.solvePnPRansac(
            points[indices],
            pixels[indices],
            intrinsics,
            None,
            iterationsCount=100,
            reprojectionError=2.0,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None or len(inliers) < 32:
            raise RuntimeError("RGB pointmap PnP failed")
        inlier_indices = indices[inliers[:, 0]]
        rotation, translation = cv2.solvePnPRefineLM(
            points[inlier_indices],
            pixels[inlier_indices],
            intrinsics,
            None,
            rotation,
            translation,
        )
        projected, _ = cv2.projectPoints(
            points[indices], rotation, translation, intrinsics, None
        )
        error = np.linalg.norm(projected[:, 0] - pixels[indices], axis=1)
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = cv2.Rodrigues(rotation)[0]
        pose[:3, 3] = translation[:, 0]
        poses.append(pose)
        diagnostics.append(
            {
                "median_reprojection_px": float(np.median(error)),
                "p90_reprojection_px": float(np.percentile(error, 90)),
                "inlier_fraction": float(len(inliers) / len(indices)),
            }
        )
    return poses, diagnostics


def crop_disparity(disparity: np.ndarray, size: int) -> tuple[np.ndarray, int]:
    height, width = disparity.shape
    side = min(height, width)
    x0 = (width - side) // 2
    small = cv2.resize(
        disparity[:, x0 : x0 + side],
        (size, size),
        interpolation=cv2.INTER_LINEAR,
    )
    return small * (size / side), x0


def render_anchor(
    disparity: np.ndarray,
    anchor_pose: np.ndarray,
    target_pose: np.ndarray,
    anchor_world: np.ndarray,
    confidence: np.ndarray,
    intrinsics: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    size = anchor_world.shape[0]
    small_disparity, _ = crop_disparity(disparity, size)
    anchor_camera = (
        anchor_world.reshape(-1, 3) @ anchor_pose[:3, :3].T
        + anchor_pose[:3, 3]
    )
    reprojection, _ = cv2.projectPoints(
        anchor_world.reshape(-1, 3),
        cv2.Rodrigues(anchor_pose[:3, :3])[0],
        anchor_pose[:3, 3],
        intrinsics,
        None,
    )
    yy, xx = np.mgrid[:size, :size]
    reprojection_error = np.linalg.norm(
        reprojection[:, 0] - np.stack((xx, yy), axis=-1).reshape(-1, 2), axis=1
    ).reshape(size, size)
    valid = (
        np.isfinite(small_disparity)
        & (small_disparity > 0)
        & np.isfinite(anchor_camera[:, 2].reshape(size, size))
        & (anchor_camera[:, 2].reshape(size, size) > 0)
        & (reprojection_error < 2.0)
    )
    threshold = np.percentile(confidence[valid], 25)
    valid &= confidence >= threshold
    q = float(
        np.median(
            anchor_camera[:, 2].reshape(size, size)[valid]
            * small_disparity[valid]
        )
    )
    depth = q / np.maximum(small_disparity, 1e-6)
    camera_points = np.stack(
        (
            (xx - intrinsics[0, 2]) * depth / intrinsics[0, 0],
            (yy - intrinsics[1, 2]) * depth / intrinsics[1, 1],
            depth,
        ),
        axis=-1,
    ).reshape(-1, 3)
    world = (
        (camera_points - anchor_pose[:3, 3]) @ anchor_pose[:3, :3]
    )
    target = world @ target_pose[:3, :3].T + target_pose[:3, 3]
    z = target[:, 2]
    u = intrinsics[0, 0] * target[:, 0] / z + intrinsics[0, 2]
    v = intrinsics[1, 1] * target[:, 1] / z + intrinsics[1, 2]
    finite = np.isfinite(u) & np.isfinite(v) & np.isfinite(z) & (z > 0)
    zbuffer = np.full((size, size), np.inf, dtype=np.float64)
    u0 = np.floor(np.where(finite, u, -1)).astype(np.int64)
    v0 = np.floor(np.where(finite, v, -1)).astype(np.int64)
    for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
        ui, vi = u0 + du, v0 + dv
        inside = finite & (ui >= 0) & (ui < size) & (vi >= 0) & (vi < size)
        np.minimum.at(zbuffer, (vi[inside], ui[inside]), z[inside])
    mask = np.isfinite(zbuffer)
    propagated = np.zeros_like(zbuffer, dtype=np.float32)
    propagated[mask] = q / zbuffer[mask]
    return propagated, mask, q


def main() -> None:
    args = parse_args()
    prediction_paths = sorted(args.prediction_dir.glob("disparity_*.npy"))[
        : args.max_frames
    ]
    if not prediction_paths:
        raise RuntimeError("No input disparities found")
    predictions = [np.load(path).astype(np.float32).squeeze() for path in prediction_paths]
    local = np.load(args.slam3r_dir / "local_pcds.npy")[: len(predictions)]
    world = np.load(args.slam3r_dir / "registered_pcds.npy")[: len(predictions)]
    confidence = np.load(args.slam3r_dir / "registered_confs.npy")[: len(predictions)]
    intrinsics = infer_intrinsics(local)
    poses, diagnostics = estimate_poses(world, confidence, intrinsics)
    size = world.shape[1]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scales = []
    for index, current in enumerate(predictions):
        anchor_index = (
            index // args.anchor_stride * args.anchor_stride
            if args.anchor_stride
            else 0
        )
        propagated, mask, q = render_anchor(
            predictions[anchor_index],
            poses[anchor_index],
            poses[index],
            world[anchor_index],
            confidence[anchor_index],
            intrinsics,
        )
        scales.append(q)
        height, width = current.shape
        side = min(height, width)
        x0 = (width - side) // 2
        native_propagated = cv2.resize(
            propagated, (side, side), interpolation=cv2.INTER_LINEAR
        ) * (side / size)
        native_mask = cv2.resize(
            mask.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        output = current.copy()
        center = output[:, x0 : x0 + side]
        center[native_mask] += args.innovation_scale * (
            native_propagated[native_mask] - center[native_mask]
        )
        np.save(args.output_dir / f"disparity_{index:05d}.npy", output)
        print(
            f"{index:04d} anchor={anchor_index:04d} "
            f"coverage={native_mask.mean():.4f} q={q:.6f}",
            flush=True,
        )
    metadata = {
        "input_contract": "stereo RGB video only; no calibration or recorded pose",
        "intrinsics_from_rgb_pointmaps": intrinsics.tolist(),
        "pose_diagnostics": diagnostics,
        "anchor_scales": scales,
        "anchor_stride": args.anchor_stride,
        "innovation_scale": args.innovation_scale,
    }
    (args.output_dir / "rgb_pose_memory.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
