"""Ground SLAM3R world pointmaps with a frame-0 metric stereo anchor."""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--raw_keyframe_dir", type=Path, required=True)
    parser.add_argument("--prediction_dir", type=Path, required=True)
    parser.add_argument("--slam3r_prediction_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def matrix(calibration: dict, name: str) -> np.ndarray:
    item = calibration[name]
    return np.asarray(item["data"], dtype=np.float64).reshape(
        item["rows"], item["cols"]
    )


def load_poses(path: Path, count: int) -> list[np.ndarray]:
    poses = []
    with tarfile.open(path, "r:gz") as archive:
        for index in range(count):
            member = archive.extractfile(f"frame_data{index:06d}.json")
            poses.append(
                np.asarray(
                    json.loads(member.read())["camera-pose"],
                    dtype=np.float64,
                )
            )
    return poses


def fit_similarity(source: np.ndarray, target: np.ndarray) -> tuple:
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    covariance = target_centered.T @ source_centered / len(source)
    u, singular, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    correction[-1, -1] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    variance = np.mean(np.sum(source_centered**2, axis=1))
    scale = np.sum(singular * np.diag(correction)) / variance
    translation = target_mean - scale * rotation @ source_mean
    return scale, rotation, translation


def main() -> None:
    args = parse_args()
    calibration = json.loads(
        (args.keyframe_dir / "stereo_calib.json").read_text()
    )
    p1 = matrix(calibration, "P1")
    rectification = matrix(calibration, "R1")
    depth_to_disparity = -matrix(calibration, "P2")[0, 3]
    poses = load_poses(
        args.raw_keyframe_dir / "data/frame_data.tar.gz",
        args.max_frames,
    )
    registered = np.load(
        args.slam3r_prediction_dir / "registered_pcds.npy"
    ).astype(np.float64)
    confidence = np.load(
        args.slam3r_prediction_dir / "registered_confs.npy"
    ).astype(np.float64)

    anchor = np.load(
        args.prediction_dir / "disparity_00000.npy"
    ).astype(np.float64)
    height, width = anchor.shape
    side = min(height, width)
    x0 = (width - side) // 2
    anchor_crop = cv2.resize(
        anchor[:, x0 : x0 + side],
        (224, 224),
        interpolation=cv2.INTER_LINEAR,
    )
    yy, xx = np.mgrid[:224, :224]
    scale_to_small = 224.0 / side
    focal = p1[0, 0] * scale_to_small
    cx = (p1[0, 2] - x0) * scale_to_small
    cy = p1[1, 2] * scale_to_small
    depth = depth_to_disparity / np.maximum(anchor_crop, 1e-6)
    anchor_points = np.stack(
        [
            (xx - cx) * depth / focal,
            (yy - cy) * depth / focal,
            depth,
        ],
        axis=-1,
    )
    valid = (
        np.isfinite(registered[0]).all(axis=-1)
        & (confidence[0] > np.percentile(confidence[0], 25))
        & np.isfinite(anchor_points).all(axis=-1)
        & (anchor_crop > 0)
    )
    sample = np.flatnonzero(valid.ravel())[::8]
    similarity = fit_similarity(
        registered[0].reshape(-1, 3)[sample],
        anchor_points.reshape(-1, 3)[sample],
    )
    metric_world = (
        similarity[0]
        * (registered @ similarity[1].T)
        + similarity[2]
    )

    rectification_pose = np.eye(4, dtype=np.float64)
    rectification_pose[:3, :3] = rectification
    frame0_to_keyframe = (
        np.linalg.inv(poses[0]) @ np.linalg.inv(rectification_pose)
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "scale": float(similarity[0]),
        "rotation": similarity[1].tolist(),
        "translation": similarity[2].tolist(),
        "alpha": args.alpha,
    }
    for index in range(min(args.max_frames, len(metric_world))):
        current = np.load(
            args.prediction_dir / f"disparity_{index:05d}.npy"
        ).astype(np.float32)
        transform = (
            rectification_pose @ poses[index] @ frame0_to_keyframe
        )
        points = metric_world[index]
        points_current = (
            points @ transform[:3, :3].T + transform[:3, 3]
        )
        slam_disparity = (
            depth_to_disparity
            / np.maximum(points_current[..., 2], 1e-6)
        )
        slam_native = cv2.resize(
            slam_disparity.astype(np.float32),
            (side, height),
            interpolation=cv2.INTER_LINEAR,
        )
        output = current.copy()
        center = output[:, x0 : x0 + side]
        usable = (
            np.isfinite(slam_native)
            & (slam_native > 0)
            & (slam_native < 576)
        )
        center[usable] += args.alpha * (
            slam_native[usable] - center[usable]
        )
        np.save(
            args.output_dir / f"disparity_{index:05d}.npy",
            output,
        )
    (args.output_dir / "metric_grounding.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
