"""Benchmark the integrated LAS2-S + RGB pose + metric-memory stream."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from estimate_scared_metric_poses import matrix, sample_disparity
from kmm_triton import render_zbuffer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--las2_source", type=Path, required=True)
    parser.add_argument("--small_checkpoint", type=Path, required=True)
    parser.add_argument("--large_checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--max_disp", type=int, default=192)
    parser.add_argument("--matcher", choices=("klt", "sift"), default="klt")
    parser.add_argument("--min_inlier_bbox_fraction", type=float, default=0.1)
    parser.add_argument(
        "--intrinsics_mode", choices=("calibrated", "canonical"), default="calibrated"
    )
    parser.add_argument("--canonical_focal_ratio", type=float, default=1.0)
    return parser.parse_args()


def prepare_stereo(
    left: np.ndarray,
    right: np.ndarray,
    height: int,
    device: torch.device,
):
    tensors = []
    for image in (left, right):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
        tensor = tensor[None].float().to(device)
        width = round(image.shape[1] * height / image.shape[0])
        tensors.append(
            F.interpolate(
                tensor,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
        )
    return tensors


def build_model(source: Path, checkpoint: Path, size: str, max_disp: int):
    sys.path.insert(0, str(source.resolve()))
    from core.models import build_model as make_model, load_model_weights

    model = make_model(
        "las2", fnet_pretrained=False, model_size=size, max_disp=max_disp
    )
    weights = torch.load(checkpoint, map_location="cpu", weights_only=False)
    load_model_weights(model, weights, strict=True)
    return model.cuda().eval()


def predict(model, left, right, max_disp):
    with torch.inference_mode():
        return model(left, right, max_disp=max_disp, test_mode=True).float()[0, 0]


def percentile_summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values) * 1000
    return {
        "mean_ms": float(array.mean()),
        "p50_ms": float(np.median(array)),
        "p95_ms": float(np.percentile(array, 95)),
        "fps_from_mean": float(1000 / array.mean()),
    }


def main() -> None:
    args = parse_args()
    cv2.setRNGSeed(0)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    data_dir = args.keyframe_dir / "data"
    left_paths = sorted((data_dir / "left_rectified").glob("*.png"))[:20]
    right_paths = sorted((data_dir / "right_rectified").glob("*.png"))[:20]
    left_images = [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in left_paths]
    right_images = [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in right_paths]
    native_height, native_width = left_images[0].shape[:2]
    solver_width = round(native_width * args.input_height / native_height)
    scale_x = solver_width / native_width
    scale_y = args.input_height / native_height

    if args.intrinsics_mode == "canonical":
        focal = args.canonical_focal_ratio * solver_width
        camera = np.asarray(
            [
                [focal, 0, (solver_width - 1) / 2],
                [0, focal, (args.input_height - 1) / 2],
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
        camera = np.asarray(
            [
                [projection[0, 0] * scale_x, 0, projection[0, 2] * scale_x],
                [0, projection[1, 1] * scale_y, projection[1, 2] * scale_y],
                [0, 0, 1],
            ],
            dtype=np.float64,
        )
        depth_to_disparity = -matrix(calibration, "P2")[0, 3] * scale_x
    small_model = build_model(
        args.las2_source, args.small_checkpoint, "s", args.max_disp
    )
    large_model = build_model(
        args.las2_source, args.large_checkpoint, "l", args.max_disp
    )

    warm_left, warm_right = prepare_stereo(
        left_images[0], right_images[0], args.input_height, device
    )
    for _ in range(5):
        predict(small_model, warm_left, warm_right, args.max_disp)
        predict(large_model, warm_left, warm_right, args.max_disp)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    anchor_start = time.perf_counter()
    anchor_left, anchor_right = prepare_stereo(
        left_images[0], right_images[0], args.input_height, device
    )
    anchor_disparity_cuda = predict(
        large_model, anchor_left, anchor_right, args.max_disp
    )
    anchor_disparity = anchor_disparity_cuda.cpu().numpy()
    anchor_gray = cv2.resize(
        cv2.cvtColor(left_images[0], cv2.COLOR_BGR2GRAY),
        (solver_width, args.input_height),
        interpolation=cv2.INTER_AREA,
    )
    if args.matcher == "sift":
        sift = cv2.SIFT_create(nfeatures=4096)
        anchor_keypoints, anchor_descriptors = sift.detectAndCompute(
            anchor_gray, None
        )
        anchor_pixels = np.asarray(
            [keypoint.pt for keypoint in anchor_keypoints], dtype=np.float32
        )
        matcher = cv2.BFMatcher(cv2.NORM_L2)
    else:
        anchor_pixels = cv2.goodFeaturesToTrack(
            anchor_gray,
            maxCorners=1024,
            qualityLevel=0.001,
            minDistance=3,
            blockSize=7,
        )[:, 0]
    yy, xx = np.mgrid[: args.input_height, :solver_width]
    valid = np.isfinite(anchor_disparity) & (anchor_disparity > 0)
    depth = depth_to_disparity / anchor_disparity[valid]
    dense_points = np.stack(
        (
            (xx[valid] - camera[0, 2]) * depth / camera[0, 0],
            (yy[valid] - camera[1, 2]) * depth / camera[1, 1],
            depth,
        ),
        axis=1,
    ).astype(np.float32)
    feature_disparity = sample_disparity(anchor_disparity, anchor_pixels)
    feature_depth = depth_to_disparity / np.maximum(feature_disparity, 1e-6)
    feature_points = np.stack(
        (
            (anchor_pixels[:, 0] - camera[0, 2])
            * feature_depth
            / camera[0, 0],
            (anchor_pixels[:, 1] - camera[1, 2])
            * feature_depth
            / camera[1, 1],
            feature_depth,
        ),
        axis=1,
    ).astype(np.float32)
    valid_features = np.isfinite(feature_disparity) & (feature_disparity > 0)
    dense_points_cuda = torch.as_tensor(dense_points, device=device)
    torch.cuda.synchronize()
    anchor_seconds = time.perf_counter() - anchor_start

    frame_times = []
    pose_times = []
    valid_pose_count = 0
    for repeat in range(args.repeats + 1):
        for index in range(1, len(left_images)):
            torch.cuda.synchronize()
            start = time.perf_counter()
            left, right = prepare_stereo(
                left_images[index],
                right_images[index],
                args.input_height,
                device,
            )
            current_disparity = predict(
                small_model, left, right, args.max_disp
            )

            pose_start = time.perf_counter()
            current_gray = cv2.resize(
                cv2.cvtColor(left_images[index], cv2.COLOR_BGR2GRAY),
                (solver_width, args.input_height),
                interpolation=cv2.INTER_AREA,
            )
            if args.matcher == "sift":
                current_keypoints, current_descriptors = sift.detectAndCompute(
                    current_gray, None
                )
                pairs = matcher.knnMatch(
                    anchor_descriptors, current_descriptors, k=2
                )
                good = [
                    first
                    for pair in pairs
                    if len(pair) == 2
                    for first, second in [pair]
                    if first.distance < 0.75 * second.distance
                    and valid_features[first.queryIdx]
                ]
                object_points = np.asarray(
                    [feature_points[item.queryIdx] for item in good],
                    dtype=np.float32,
                )
                image_points = np.asarray(
                    [current_keypoints[item.trainIdx].pt for item in good],
                    dtype=np.float32,
                )
            else:
                tracked, forward_valid, _ = cv2.calcOpticalFlowPyrLK(
                    anchor_gray,
                    current_gray,
                    anchor_pixels[:, None],
                    None,
                    winSize=(21, 21),
                    maxLevel=3,
                )
                returned, backward_valid, _ = cv2.calcOpticalFlowPyrLK(
                    current_gray,
                    anchor_gray,
                    tracked,
                    None,
                    winSize=(21, 21),
                    maxLevel=3,
                )
                keep = (
                    forward_valid[:, 0].astype(bool)
                    & backward_valid[:, 0].astype(bool)
                    & valid_features
                    & (
                        np.linalg.norm(
                            returned[:, 0] - anchor_pixels, axis=1
                        )
                        < 1.0
                    )
                )
                object_points = feature_points[keep]
                image_points = tracked[keep, 0]
            if len(object_points) >= 12:
                success, rotation, translation, consensus = cv2.solvePnPRansac(
                    object_points,
                    image_points,
                    camera,
                    None,
                    iterationsCount=1000,
                    reprojectionError=2.0,
                    confidence=0.999,
                    flags=cv2.SOLVEPNP_EPNP,
                )
            else:
                success, consensus = False, None
            pose_valid = success and consensus is not None and len(consensus) >= 12
            if pose_valid:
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
                projected = cv2.projectPoints(
                    object_points[consensus],
                    rotation,
                    translation,
                    camera,
                    None,
                )[0][:, 0]
                reprojection = np.median(
                    np.linalg.norm(
                        projected - image_points[consensus], axis=1
                    )
                )
                transformed = (
                    object_points[consensus] @ rotation_matrix.T
                    + translation[:, 0]
                )
                extent = np.ptp(image_points[consensus], axis=0)
                pose_valid = (
                    reprojection <= 1.0
                    and (transformed[:, 2] > 0).mean() >= 0.99
                    and extent[0] * extent[1]
                    / (solver_width * args.input_height)
                    >= args.min_inlier_bbox_fraction
                )
                pose = np.eye(4, dtype=np.float32)
                pose[:3, :3] = rotation_matrix
                pose[:3, 3] = translation[:, 0]
            pose_times.append(time.perf_counter() - pose_start)

            output = current_disparity.clone()
            if pose_valid:
                pose_cuda = torch.as_tensor(pose, device=device)
                points_current = (
                    dense_points_cuda @ pose_cuda[:3, :3].T + pose_cuda[:3, 3]
                )
                zbuffer = render_zbuffer(
                    points_current,
                    args.input_height,
                    solver_width,
                    camera[0, 0],
                    camera[0, 2],
                    camera[1, 2],
                    focal_y=camera[1, 1],
                )
                propagated = torch.isfinite(zbuffer)
                output[propagated] += 0.95 * (
                    depth_to_disparity / zbuffer[propagated]
                    - output[propagated]
                )
                valid_pose_count += repeat > 0
            output = F.interpolate(
                output[None, None],
                size=(native_height, native_width),
                mode="bilinear",
                align_corners=False,
            )[0, 0] / scale_x
            torch.cuda.synchronize()
            if repeat > 0:
                frame_times.append(time.perf_counter() - start)

    result = {
        "hardware": torch.cuda.get_device_name(0),
        "matcher": args.matcher,
        "intrinsics_mode": args.intrinsics_mode,
        "timing_scope": (
            f"in-memory BGR-to-tensor/grayscale preprocessing, LAS2-S, CPU {args.matcher.upper()}/PnP, "
            "CUDA z-buffer/fusion, native upsampling; GPU synchronized; disk I/O and model loading excluded"
        ),
        "anchor_startup": {
            "scope": "LAS2-L inference, anchor grayscale/features, metric point cloud",
            "latency_ms": anchor_seconds * 1000,
        },
        "steady_state": percentile_summary(frame_times),
        "pose_frontend": percentile_summary(pose_times[len(left_images) - 1 :]),
        "measured_frames": len(frame_times),
        "valid_pose_fraction": valid_pose_count / len(frame_times),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "input_solver_size": [args.input_height, solver_width],
        "output_size": [native_height, native_width],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
