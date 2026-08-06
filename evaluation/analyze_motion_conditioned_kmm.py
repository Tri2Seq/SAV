"""Fit a simple motion-conditioned KMM coefficient on SCARED clips."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


ALPHAS = np.linspace(0.0, 1.25, 26)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--raw_root", type=Path, required=True)
    parser.add_argument("--anchor_root", type=Path, required=True)
    parser.add_argument("--experiment_root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def matrix(calibration: dict, name: str) -> np.ndarray:
    item = calibration[name]
    return np.asarray(item["data"], dtype=np.float64).reshape(
        item["rows"], item["cols"]
    )


def projected_motion(
    pose: np.ndarray,
    camera: np.ndarray,
    disparity: np.ndarray,
    depth_to_disparity: float,
) -> float:
    height, width = disparity.shape
    yy, xx = np.mgrid[4:height:8, 4:width:8]
    sampled = cv2.remap(
        disparity.astype(np.float32),
        xx.astype(np.float32),
        yy.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
    )
    depth = depth_to_disparity / np.maximum(sampled, 1e-6)
    points = np.stack(
        (
            (xx - camera[0, 2]) * depth / camera[0, 0],
            (yy - camera[1, 2]) * depth / camera[1, 1],
            depth,
        ),
        axis=-1,
    ).reshape(-1, 3)
    source = np.stack((xx, yy), axis=-1).reshape(-1, 2)
    transformed = points @ pose[:3, :3].T + pose[:3, 3]
    projected = np.stack(
        (
            camera[0, 0] * transformed[:, 0] / transformed[:, 2]
            + camera[0, 2],
            camera[1, 1] * transformed[:, 1] / transformed[:, 2]
            + camera[1, 2],
        ),
        axis=1,
    )
    inside = (
        (transformed[:, 2] > 0)
        & (projected[:, 0] >= 0)
        & (projected[:, 0] < width)
        & (projected[:, 1] >= 0)
        & (projected[:, 1] < height)
    )
    return float(np.median(np.linalg.norm(projected[inside] - source[inside], axis=1)))


def main() -> None:
    args = parse_args()
    clips = []
    for pose_path in sorted((args.experiment_root / "poses").glob("d*k*.npz")):
        clip = pose_path.stem
        dataset_id, keyframe_id = clip[1:].split("k")
        data_dir = (
            args.data_root
            / f"dataset_{dataset_id}"
            / f"keyframe_{keyframe_id}"
        )
        raw_dir = (
            args.raw_root
            / f"dataset_{dataset_id}"
            / f"keyframe_{keyframe_id}"
        )
        anchor_dir = (
            args.anchor_root
            / f"dataset_{dataset_id}"
            / f"keyframe_{keyframe_id}"
        )
        output_dir = args.experiment_root / "predictions" / clip
        frame_count = min(len(list(raw_dir.glob("disparity_*.npy"))), 20)
        pose_data = np.load(pose_path)
        poses = pose_data["poses"]
        valid = pose_data["valid"]
        camera = pose_data["camera_matrix"]
        anchor = np.load(anchor_dir / "disparity_00000.npy").squeeze()
        height, width = anchor.shape
        native = cv2.imread(
            str(data_dir / "data/left_rectified/000000.png"),
            cv2.IMREAD_GRAYSCALE,
        )
        scale = width / native.shape[1]
        calibration = json.loads((data_dir / "stereo_calib.json").read_text())
        depth_to_disparity = -matrix(calibration, "P2")[0, 3] * scale
        motions = []
        errors = []
        for index in range(frame_count):
            motions.append(
                projected_motion(
                    poses[index], camera, anchor, depth_to_disparity
                )
                if valid[index]
                else np.nan
            )
            current = np.load(
                raw_dir / f"disparity_{index:05d}.npy"
            ).astype(np.float32).squeeze()
            fused = np.load(
                output_dir / f"disparity_{index:05d}.npy"
            ).astype(np.float32).squeeze()
            memory = (fused - 0.25 * current) / 0.75
            target = (
                cv2.imread(
                    str(data_dir / f"data/disparity/{index:06d}.png"),
                    cv2.IMREAD_UNCHANGED,
                ).astype(np.float32)
                / 128.0
            )
            target = cv2.resize(
                target,
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            ) * scale
            mask = (
                (target > 0)
                & np.isfinite(current)
                & (current > 0)
                & np.isfinite(memory)
                & (memory > 0)
            )
            delta = memory - current
            errors.append(
                [
                    float(np.abs(current[mask] + alpha * delta[mask] - target[mask]).mean())
                    for alpha in ALPHAS
                ]
            )
        clips.append(
            {
                "name": clip,
                "motions": np.asarray(motions),
                "errors": np.asarray(errors),
            }
        )

    def score(cap: float, threshold: float, width: float):
        per_clip = []
        for clip in clips:
            motion = clip["motions"]
            alpha = cap / (
                1.0 + np.exp(np.clip(-(motion - threshold) / width, -60, 60))
            )
            alpha[~np.isfinite(alpha)] = 0
            alpha[0] = cap
            frame_errors = [
                np.interp(value, ALPHAS, row)
                for value, row in zip(alpha, clip["errors"])
            ]
            per_clip.append(float(np.mean(frame_errors)))
        return float(np.mean(per_clip)), per_clip

    all_motion = np.concatenate(
        [clip["motions"][np.isfinite(clip["motions"])] for clip in clips]
    )
    best = (np.inf, None)
    for cap in (0.5, 0.75, 1.0, 1.25):
        for threshold in np.linspace(0, np.percentile(all_motion, 95), 41):
            for transition_width in (0.25, 0.5, 1, 2, 4, 8, 16, 32):
                value, per_clip = score(cap, threshold, transition_width)
                if value < best[0]:
                    best = (
                        value,
                        {
                            "cap": cap,
                            "threshold_px": float(threshold),
                            "transition_width_px": transition_width,
                            "per_clip_epe_px": per_clip,
                        },
                    )
    fixed = {
        str(alpha): float(
            np.mean([clip["errors"][:, index].mean() for clip in clips])
        )
        for index, alpha in enumerate(ALPHAS)
    }
    output = {
        "protocol": {
            "fit_datasets": "SCARED datasets1-5",
            "num_clips": len(clips),
            "num_frames": int(sum(len(clip["motions"]) for clip in clips)),
            "motion_definition": "median anchor-depth-induced image displacement",
        },
        "motion_percentiles_px": dict(
            zip(
                ("min", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "max"),
                np.percentile(all_motion, (0, 10, 25, 50, 75, 90, 95, 99, 100)).tolist(),
            )
        ),
        "best_gate": {"macro_epe_px": best[0], **best[1]},
        "fixed_alpha_macro_epe_px": fixed,
        "clips": [clip["name"] for clip in clips],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
