"""Estimate direct metric SCARED motion from stereo depth and image matches.

The estimator uses no robot pose.  Anchor disparity supplies metric 3-D points;
SIFT temporal matches and PnP-RANSAC recover the anchor-to-current transform.
The output can be consumed by ``propagate_scared_kinematic_memory.py`` through
``--relative_pose_file``.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--anchor_disparity", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--ratio", type=float, default=0.75)
    parser.add_argument("--min_inliers", type=int, default=12)
    parser.add_argument("--ransac_threshold", type=float, default=2.0)
    parser.add_argument("--disparity_scale", type=float, default=1.0)
    parser.add_argument("--disparity_divisor", type=float, default=1.0)
    parser.add_argument("--max_pose_reprojection", type=float, default=1.0)
    parser.add_argument("--min_positive_depth_fraction", type=float, default=0.99)
    parser.add_argument("--min_inlier_bbox_fraction", type=float, default=0.25)
    return parser.parse_args()


def matrix(calibration: dict, name: str) -> np.ndarray:
    item = calibration[name]
    return np.asarray(item["data"], dtype=np.float64).reshape(
        item["rows"], item["cols"]
    )


def image_paths(directory: Path) -> list[Path]:
    return sorted([*directory.glob("*.png"), *directory.glob("*.jpg")])


def load_gray(path: Path, size: tuple[int, int]) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise IOError(f"Could not read {path}")
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def sample_disparity(disparity: np.ndarray, points: np.ndarray) -> np.ndarray:
    return cv2.remap(
        disparity.astype(np.float32),
        points[:, 0][None].astype(np.float32),
        points[:, 1][None].astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )[0]


def main() -> None:
    args = parse_args()
    cv2.setRNGSeed(0)
    start = time.perf_counter()
    data_dir = args.keyframe_dir / "data"
    left_paths = image_paths(data_dir / "left_rectified")[: args.max_frames]
    if not left_paths:
        raise RuntimeError(f"No left images under {data_dir}")

    if args.anchor_disparity.suffix == ".npy":
        disparity = np.load(args.anchor_disparity).astype(np.float32).squeeze()
    else:
        disparity = cv2.imread(str(args.anchor_disparity), cv2.IMREAD_UNCHANGED)
        if disparity is None:
            raise IOError(f"Could not read {args.anchor_disparity}")
        disparity = disparity.astype(np.float32).squeeze()
    disparity *= args.disparity_scale / args.disparity_divisor
    height, width = disparity.shape
    native = cv2.imread(str(left_paths[0]), cv2.IMREAD_GRAYSCALE)
    if native is None:
        raise IOError(f"Could not read {left_paths[0]}")
    native_height, native_width = native.shape

    calibration = json.loads(
        (args.keyframe_dir / "stereo_calib.json").read_text()
    )
    projection = matrix(calibration, "P1")
    scale_x = width / native_width
    scale_y = height / native_height
    camera = np.array(
        [
            [projection[0, 0] * scale_x, 0, projection[0, 2] * scale_x],
            [0, projection[1, 1] * scale_y, projection[1, 2] * scale_y],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )
    depth_to_disparity = -matrix(calibration, "P2")[0, 3] * scale_x

    sift = cv2.SIFT_create(nfeatures=4096)
    anchor = load_gray(left_paths[0], (width, height))
    anchor_start = time.perf_counter()
    anchor_keypoints, anchor_descriptors = sift.detectAndCompute(anchor, None)
    anchor_seconds = time.perf_counter() - anchor_start
    if anchor_descriptors is None:
        raise RuntimeError("No SIFT descriptors in anchor image")
    anchor_pixels = np.asarray(
        [keypoint.pt for keypoint in anchor_keypoints], dtype=np.float32
    )
    anchor_disp = sample_disparity(disparity, anchor_pixels)
    valid_anchor = np.isfinite(anchor_disp) & (anchor_disp > 0)
    anchor_depth = depth_to_disparity / np.maximum(anchor_disp, 1e-6)
    anchor_points = np.stack(
        [
            (anchor_pixels[:, 0] - camera[0, 2])
            * anchor_depth
            / camera[0, 0],
            (anchor_pixels[:, 1] - camera[1, 2])
            * anchor_depth
            / camera[1, 1],
            anchor_depth,
        ],
        axis=1,
    ).astype(np.float32)

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    poses = np.repeat(np.eye(4, dtype=np.float64)[None], len(left_paths), axis=0)
    valid = np.zeros(len(left_paths), dtype=bool)
    matches = np.zeros(len(left_paths), dtype=np.int32)
    inliers = np.zeros(len(left_paths), dtype=np.int32)
    reprojection = np.full(len(left_paths), np.inf, dtype=np.float64)
    positive_depth_fraction = np.zeros(len(left_paths), dtype=np.float64)
    inlier_bbox_fraction = np.zeros(len(left_paths), dtype=np.float64)
    detection_seconds = np.zeros(len(left_paths), dtype=np.float64)
    matching_seconds = np.zeros(len(left_paths), dtype=np.float64)
    pnp_seconds = np.zeros(len(left_paths), dtype=np.float64)
    valid[0] = True
    reprojection[0] = 0

    for index, path in enumerate(left_paths[1:], start=1):
        current = load_gray(path, (width, height))
        operation_start = time.perf_counter()
        current_keypoints, current_descriptors = sift.detectAndCompute(
            current, None
        )
        detection_seconds[index] = time.perf_counter() - operation_start
        if current_descriptors is None:
            print(f"{index:04d} failed=no_descriptors", flush=True)
            continue
        operation_start = time.perf_counter()
        pairs = matcher.knnMatch(anchor_descriptors, current_descriptors, k=2)
        good = [
            first
            for first, second in pairs
            if first.distance < args.ratio * second.distance
            and valid_anchor[first.queryIdx]
        ]
        matching_seconds[index] = time.perf_counter() - operation_start
        matches[index] = len(good)
        if len(good) < args.min_inliers:
            print(f"{index:04d} matches={len(good)} failed=few_matches", flush=True)
            continue
        object_points = np.asarray(
            [anchor_points[item.queryIdx] for item in good], dtype=np.float32
        )
        image_points = np.asarray(
            [current_keypoints[item.trainIdx].pt for item in good],
            dtype=np.float32,
        )
        operation_start = time.perf_counter()
        success, rotation, translation, consensus = cv2.solvePnPRansac(
            object_points,
            image_points,
            camera,
            None,
            iterationsCount=1000,
            reprojectionError=args.ransac_threshold,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not success or consensus is None or len(consensus) < args.min_inliers:
            print(
                f"{index:04d} matches={len(good)} failed=pnp",
                flush=True,
            )
            continue
        consensus = consensus[:, 0]
        rotation, translation = cv2.solvePnPRefineLM(
            object_points[consensus],
            image_points[consensus],
            camera,
            None,
            rotation,
            translation,
        )
        rotation_matrix = cv2.Rodrigues(rotation)[0]
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = rotation_matrix
        pose[:3, 3] = translation[:, 0]
        projected = cv2.projectPoints(
            object_points[consensus], rotation, translation, camera, None
        )[0][:, 0]
        error = np.linalg.norm(projected - image_points[consensus], axis=1)
        transformed = (
            object_points[consensus] @ rotation_matrix.T + translation[:, 0]
        )
        positive_depth_fraction[index] = float((transformed[:, 2] > 0).mean())
        extent = np.ptp(image_points[consensus], axis=0)
        inlier_bbox_fraction[index] = float(
            extent[0] * extent[1] / (width * height)
        )
        inliers[index] = len(consensus)
        reprojection[index] = float(np.median(error))
        pnp_seconds[index] = time.perf_counter() - operation_start
        accepted = (
            reprojection[index] <= args.max_pose_reprojection
            and positive_depth_fraction[index]
            >= args.min_positive_depth_fraction
            and inlier_bbox_fraction[index]
            >= args.min_inlier_bbox_fraction
        )
        if accepted:
            poses[index] = pose
            valid[index] = True
        print(
            f"{index:04d} matches={len(good)} inliers={len(consensus)} "
            f"median_reprojection={reprojection[index]:.3f} "
            f"accepted={accepted}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        poses=poses,
        valid=valid,
        matches=matches,
        inliers=inliers,
        median_reprojection=reprojection,
        positive_depth_fraction=positive_depth_fraction,
        inlier_bbox_fraction=inlier_bbox_fraction,
        anchor_detection_seconds=np.asarray(anchor_seconds),
        detection_seconds=detection_seconds,
        matching_seconds=matching_seconds,
        pnp_seconds=pnp_seconds,
        frame_names=np.asarray([path.name for path in left_paths]),
        disparity_scale=np.asarray(args.disparity_scale),
        disparity_divisor=np.asarray(args.disparity_divisor),
        anchor_disparity_path=np.asarray(str(args.anchor_disparity.resolve())),
        run_command=np.asarray(shlex.join(sys.argv)),
        camera_matrix=camera,
        projection_left=projection,
        projection_right=matrix(calibration, "P2"),
        rectification_left=matrix(calibration, "R1"),
        native_size=np.asarray([native_height, native_width]),
        solver_size=np.asarray([height, width]),
        solver_config=np.asarray(
            json.dumps(
                {
                    "sift_nfeatures": 4096,
                    "matcher": "BFMatcher_L2_knn2",
                    "ratio": args.ratio,
                    "min_inliers": args.min_inliers,
                    "pnp": "EPNP_RANSAC_then_LM",
                    "ransac_iterations": 1000,
                    "ransac_threshold_px": args.ransac_threshold,
                    "ransac_confidence": 0.999,
                    "opencv_rng_seed": 0,
                    "max_pose_reprojection": args.max_pose_reprojection,
                    "min_positive_depth_fraction": (
                        args.min_positive_depth_fraction
                    ),
                    "min_inlier_bbox_fraction": args.min_inlier_bbox_fraction,
                },
                sort_keys=True,
            )
        ),
        elapsed_seconds=np.asarray(time.perf_counter() - start),
    )
    print(
        f"Wrote {valid.sum()}/{len(valid)} valid direct poses to {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
