"""Estimate metric SCARED motion from RoMa RGB matches and stereo depth."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from romatch import roma_outdoor

from estimate_scared_metric_poses import image_paths, matrix, sample_disparity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--anchor_disparity", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--num_matches", type=int, default=5000)
    parser.add_argument("--min_inliers", type=int, default=24)
    parser.add_argument("--ransac_threshold", type=float, default=2.0)
    parser.add_argument("--max_pose_reprojection", type=float, default=1.0)
    parser.add_argument("--min_positive_depth_fraction", type=float, default=0.99)
    parser.add_argument("--min_inlier_bbox_fraction", type=float, default=0.1)
    parser.add_argument(
        "--intrinsics_mode", choices=("calibrated", "canonical"), default="calibrated"
    )
    parser.add_argument("--canonical_focal_ratio", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cv2.setRNGSeed(0)
    torch.manual_seed(0)
    start = time.perf_counter()
    left_paths = image_paths(
        args.keyframe_dir / "data" / "left_rectified"
    )[: args.max_frames]
    disparity = np.load(args.anchor_disparity).astype(np.float32).squeeze()
    height, width = disparity.shape
    native = cv2.imread(str(left_paths[0]), cv2.IMREAD_GRAYSCALE)
    native_height, native_width = native.shape

    scale_x = width / native_width
    scale_y = height / native_height
    if args.intrinsics_mode == "canonical":
        focal = args.canonical_focal_ratio * width
        camera = np.array(
            [
                [focal, 0, (width - 1) / 2],
                [0, focal, (height - 1) / 2],
                [0, 0, 1],
            ],
            dtype=np.float64,
        )
        depth_to_disparity = focal
    else:
        calibration = json.loads(
            (args.keyframe_dir / "stereo_calib.json").read_text()
        )
        projection = matrix(calibration, "P1")
        camera = np.array(
            [
                [projection[0, 0] * scale_x, 0, projection[0, 2] * scale_x],
                [0, projection[1, 1] * scale_y, projection[1, 2] * scale_y],
                [0, 0, 1],
            ],
            dtype=np.float64,
        )
        depth_to_disparity = -matrix(calibration, "P2")[0, 3] * scale_x
    model = roma_outdoor(device="cuda", use_custom_corr=False)

    poses = np.repeat(np.eye(4, dtype=np.float64)[None], len(left_paths), axis=0)
    valid = np.zeros(len(left_paths), dtype=bool)
    matches_per_frame = np.zeros(len(left_paths), dtype=np.int32)
    inliers = np.zeros(len(left_paths), dtype=np.int32)
    reprojection = np.full(len(left_paths), np.inf, dtype=np.float64)
    bbox_fraction = np.zeros(len(left_paths), dtype=np.float64)
    matching_seconds = np.zeros(len(left_paths), dtype=np.float64)
    valid[0] = True
    reprojection[0] = 0

    for index, path in enumerate(left_paths[1:], start=1):
        operation_start = time.perf_counter()
        warp, certainty = model.match(
            str(left_paths[0]), str(path), device="cuda"
        )
        sampled, _ = model.sample(warp, certainty, num=args.num_matches)
        anchor_pixels, current_pixels = model.to_pixel_coordinates(
            sampled,
            native_height,
            native_width,
            native_height,
            native_width,
        )
        anchor_pixels = anchor_pixels.cpu().numpy().astype(np.float32)
        current_pixels = current_pixels.cpu().numpy().astype(np.float32)
        anchor_pixels *= np.asarray([scale_x, scale_y], dtype=np.float32)
        current_pixels *= np.asarray([scale_x, scale_y], dtype=np.float32)
        matching_seconds[index] = time.perf_counter() - operation_start

        sampled_disparity = sample_disparity(disparity, anchor_pixels)
        keep = np.isfinite(sampled_disparity) & (sampled_disparity > 0)
        anchor_pixels = anchor_pixels[keep]
        current_pixels = current_pixels[keep]
        sampled_disparity = sampled_disparity[keep]
        matches_per_frame[index] = len(anchor_pixels)
        depth = depth_to_disparity / sampled_disparity
        object_points = np.stack(
            [
                (anchor_pixels[:, 0] - camera[0, 2]) * depth / camera[0, 0],
                (anchor_pixels[:, 1] - camera[1, 2]) * depth / camera[1, 1],
                depth,
            ],
            axis=1,
        ).astype(np.float32)
        success, rotation, translation, consensus = cv2.solvePnPRansac(
            object_points,
            current_pixels,
            camera,
            None,
            iterationsCount=1000,
            reprojectionError=args.ransac_threshold,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not success or consensus is None or len(consensus) < args.min_inliers:
            print(f"{index:04d} failed=pnp matches={len(anchor_pixels)}", flush=True)
            continue
        consensus = consensus[:, 0]
        rotation, translation = cv2.solvePnPRefineLM(
            object_points[consensus],
            current_pixels[consensus],
            camera,
            None,
            rotation,
            translation,
        )
        rotation_matrix = cv2.Rodrigues(rotation)[0]
        projected = cv2.projectPoints(
            object_points[consensus], rotation, translation, camera, None
        )[0][:, 0]
        reprojection[index] = float(
            np.median(np.linalg.norm(projected - current_pixels[consensus], axis=1))
        )
        transformed = (
            object_points[consensus] @ rotation_matrix.T + translation[:, 0]
        )
        positive_fraction = float((transformed[:, 2] > 0).mean())
        extent = np.ptp(current_pixels[consensus], axis=0)
        bbox_fraction[index] = float(extent.prod() / (width * height))
        inliers[index] = len(consensus)
        accepted = (
            reprojection[index] <= args.max_pose_reprojection
            and positive_fraction >= args.min_positive_depth_fraction
            and bbox_fraction[index] >= args.min_inlier_bbox_fraction
        )
        if accepted:
            poses[index, :3, :3] = rotation_matrix
            poses[index, :3, 3] = translation[:, 0]
            valid[index] = True
        print(
            f"{index:04d} matches={len(anchor_pixels)} inliers={len(consensus)} "
            f"reprojection={reprojection[index]:.3f} "
            f"bbox={bbox_fraction[index]:.3f} accepted={accepted}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        poses=poses,
        valid=valid,
        matches=matches_per_frame,
        inliers=inliers,
        median_reprojection=reprojection,
        inlier_bbox_fraction=bbox_fraction,
        matching_seconds=matching_seconds,
        frame_names=np.asarray([path.name for path in left_paths]),
        camera_matrix=camera,
        run_command=np.asarray(shlex.join(sys.argv)),
        solver_config=np.asarray(json.dumps(vars(args), default=str, sort_keys=True)),
        elapsed_seconds=np.asarray(time.perf_counter() - start),
    )
    print(f"Wrote {valid.sum()}/{len(valid)} poses to {args.output}")


if __name__ == "__main__":
    main()
