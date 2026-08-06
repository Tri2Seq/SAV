"""Estimate scale-consistent temporal motion from RGB and stereo disparity."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--prediction_dir", type=Path, required=True)
    parser.add_argument("--endodav_root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--ratio", type=float, default=0.75)
    parser.add_argument("--max_reprojection", type=float, default=3.0)
    parser.add_argument("--frame_gap", type=int, default=1)
    parser.add_argument("--motion_solver", choices=("learned", "pnp"), default="learned")
    parser.add_argument("--matcher", choices=("sift", "klt"), default="sift")
    parser.add_argument("--min_inliers", type=int, default=12)
    parser.add_argument("--ransac_threshold", type=float, default=2.0)
    parser.add_argument("--intrinsics_correction", type=Path)
    return parser.parse_args()


def load_rgb(path: Path, size: tuple[int, int]) -> tuple[np.ndarray, torch.Tensor]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Could not read {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(np.ascontiguousarray(small)).permute(2, 0, 1)
    return small, tensor.float().div_(255.0)


def sample(values: np.ndarray, points: np.ndarray) -> np.ndarray:
    return cv2.remap(
        values,
        points[:, 0][None].astype(np.float32),
        points[:, 1][None].astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )[0]


def fit_translation_scale(
    previous: np.ndarray,
    current: np.ndarray,
    disparity: np.ndarray,
    intrinsics: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
    ratio: float,
    max_reprojection: float,
) -> tuple[float, int, int, float, float]:
    sift = cv2.SIFT_create(nfeatures=4096)
    keypoints_0, descriptors_0 = sift.detectAndCompute(
        cv2.cvtColor(previous, cv2.COLOR_RGB2GRAY), None
    )
    keypoints_1, descriptors_1 = sift.detectAndCompute(
        cv2.cvtColor(current, cv2.COLOR_RGB2GRAY), None
    )
    if descriptors_0 is None or descriptors_1 is None:
        return 0.0, 0, 0, float("inf"), 0.0
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(
        descriptors_0, descriptors_1, k=2
    )
    good = [a for a, b in pairs if a.distance < ratio * b.distance]
    if len(good) < 12:
        return 0.0, len(good), 0, float("inf"), 0.0
    pixels_0 = np.asarray([keypoints_0[m.queryIdx].pt for m in good])
    pixels_1 = np.asarray([keypoints_1[m.trainIdx].pt for m in good])
    disparities = sample(disparity.astype(np.float32), pixels_0)
    valid = np.isfinite(disparities) & (disparities > 1e-3)
    pixels_0, pixels_1, disparities = (
        pixels_0[valid], pixels_1[valid], disparities[valid]
    )
    if len(disparities) < 12:
        return 0.0, len(good), 0, float("inf"), 0.0

    inv_k = np.linalg.inv(intrinsics)
    rays = np.c_[pixels_0, np.ones(len(pixels_0))] @ inv_k.T
    points = rays / disparities[:, None]
    rotated = points @ rotation.T
    target_rays = np.c_[pixels_1, np.ones(len(pixels_1))] @ inv_k.T
    ux, uy = target_rays[:, 0], target_rays[:, 1]
    tx, ty, tz = translation
    denominator = np.c_[ux * tz - tx, uy * tz - ty]
    numerator = np.c_[
        rotated[:, 0] - ux * rotated[:, 2],
        rotated[:, 1] - uy * rotated[:, 2],
    ]
    stable = np.abs(denominator) > 1e-7
    scales = numerator[stable] / denominator[stable]
    scales = scales[np.isfinite(scales)]
    if len(scales) < 12:
        return 0.0, len(good), 0, float("inf"), 0.0
    scale = float(np.median(scales))

    transformed = rotated + scale * translation
    projected = transformed @ intrinsics.T
    projected = projected[:, :2] / projected[:, 2:3]
    errors = np.linalg.norm(projected - pixels_1, axis=1)
    inliers = np.isfinite(errors) & (errors < max_reprojection)
    if inliers.sum() >= 12:
        stable_inliers = stable[inliers]
        refined = (numerator[inliers][stable_inliers] /
                   denominator[inliers][stable_inliers])
        refined = refined[np.isfinite(refined)]
        if len(refined) >= 12:
            scale = float(np.median(refined))
            transformed = rotated + scale * translation
            projected = transformed @ intrinsics.T
            projected = projected[:, :2] / projected[:, 2:3]
            errors = np.linalg.norm(projected - pixels_1, axis=1)
            inliers = np.isfinite(errors) & (errors < max_reprojection)
    positive = float((transformed[:, 2] > 0).mean())
    median_error = float(np.median(errors[inliers])) if inliers.any() else float("inf")
    return scale, len(good), int(inliers.sum()), median_error, positive


def estimate_pnp_pose(
    previous: np.ndarray,
    current: np.ndarray,
    disparity: np.ndarray,
    intrinsics: np.ndarray,
    matcher_name: str,
    ratio: float,
    min_inliers: int,
    ransac_threshold: float,
) -> tuple[np.ndarray, int, int, float, float]:
    previous_gray = cv2.cvtColor(previous, cv2.COLOR_RGB2GRAY)
    current_gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
    if matcher_name == "sift":
        sift = cv2.SIFT_create(nfeatures=4096)
        keypoints_0, descriptors_0 = sift.detectAndCompute(previous_gray, None)
        keypoints_1, descriptors_1 = sift.detectAndCompute(current_gray, None)
        if descriptors_0 is None or descriptors_1 is None:
            return np.eye(4), 0, 0, float("inf"), 0.0
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(
            descriptors_0, descriptors_1, k=2
        )
        good = [a for a, b in pairs if a.distance < ratio * b.distance]
        pixels_0 = np.asarray([keypoints_0[m.queryIdx].pt for m in good])
        pixels_1 = np.asarray([keypoints_1[m.trainIdx].pt for m in good])
    else:
        pixels_0 = cv2.goodFeaturesToTrack(
            previous_gray,
            maxCorners=2048,
            qualityLevel=0.001,
            minDistance=3,
            blockSize=7,
        )
        if pixels_0 is None:
            return np.eye(4), 0, 0, float("inf"), 0.0
        tracked, forward_valid, _ = cv2.calcOpticalFlowPyrLK(
            previous_gray, current_gray, pixels_0, None,
            winSize=(21, 21), maxLevel=3,
        )
        returned, backward_valid, _ = cv2.calcOpticalFlowPyrLK(
            current_gray, previous_gray, tracked, None,
            winSize=(21, 21), maxLevel=3,
        )
        pixels_0 = pixels_0[:, 0]
        keep = (
            forward_valid[:, 0].astype(bool)
            & backward_valid[:, 0].astype(bool)
            & (np.linalg.norm(returned[:, 0] - pixels_0, axis=1) < 1.0)
        )
        pixels_1 = tracked[keep, 0]
        pixels_0 = pixels_0[keep]

    disparities = sample(disparity.astype(np.float32), pixels_0)
    valid = np.isfinite(disparities) & (disparities > 1e-3)
    pixels_0, pixels_1, disparities = (
        pixels_0[valid], pixels_1[valid], disparities[valid]
    )
    matches = len(disparities)
    if matches < min_inliers:
        return np.eye(4), matches, 0, float("inf"), 0.0

    rays = np.c_[pixels_0, np.ones(matches)] @ np.linalg.inv(intrinsics).T
    object_points = (rays / disparities[:, None]).astype(np.float32)
    image_points = pixels_1.astype(np.float32)
    success, rotation, translation, consensus = cv2.solvePnPRansac(
        object_points,
        image_points,
        intrinsics,
        None,
        iterationsCount=1000,
        reprojectionError=ransac_threshold,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not success or consensus is None or len(consensus) < min_inliers:
        return np.eye(4), matches, 0, float("inf"), 0.0
    consensus = consensus[:, 0]
    rotation, translation = cv2.solvePnPRefineLM(
        object_points[consensus], image_points[consensus], intrinsics, None,
        rotation, translation,
    )
    rotation_matrix = cv2.Rodrigues(rotation)[0]
    transform = np.eye(4)
    transform[:3, :3] = rotation_matrix
    transform[:3, 3] = translation[:, 0]
    projected = cv2.projectPoints(
        object_points[consensus], rotation, translation, intrinsics, None
    )[0][:, 0]
    errors = np.linalg.norm(projected - image_points[consensus], axis=1)
    transformed = object_points[consensus] @ rotation_matrix.T + translation[:, 0]
    positive = float((transformed[:, 2] > 0).mean())
    return transform, matches, len(consensus), float(np.median(errors)), positive


def main() -> None:
    args = parse_args()
    cv2.setRNGSeed(0)
    sys.path.insert(0, str(args.endodav_root))
    import models.decoders as decoders
    import models.encoders as encoders
    from utils.layers import transformation_from_parameters

    encoder = encoders.ResnetEncoder(18, False, 2)
    decoder = decoders.PoseDecoder(encoder.num_ch_enc, 1, 2)
    intrinsics_head = decoders.IntrinsicsHead(encoder.num_ch_enc)
    encoder.load_state_dict(torch.load(
        args.weights / "pose_encoder.pth", map_location="cpu", weights_only=False
    ))
    decoder.load_state_dict(torch.load(
        args.weights / "pose.pth", map_location="cpu", weights_only=False
    ))
    intrinsics_head.load_state_dict(torch.load(
        args.weights / "intrinsics_head.pth", map_location="cpu", weights_only=False
    ))
    encoder, decoder, intrinsics_head = (
        module.cuda().eval() for module in (encoder, decoder, intrinsics_head)
    )
    correction = np.ones(4, dtype=np.float64)
    principal_point_fraction = None
    if args.intrinsics_correction is not None:
        calibration = json.loads(args.intrinsics_correction.read_text())
        correction = np.asarray(calibration["multiplicative_correction"], dtype=np.float64)
        principal_point_fraction = calibration.get("principal_point_fraction")

    paths = sorted((args.keyframe_dir / "data/left_rectified").glob("*.png"))[
        : args.max_frames
    ]
    images, tensors = zip(*(load_rgb(path, (args.width, args.height)) for path in paths))
    disparities = []
    for index in range(len(paths)):
        disparity = np.load(
            args.prediction_dir / f"disparity_{index:05d}.npy"
        ).astype(np.float32).squeeze()
        native_width = disparity.shape[1]
        disparity = cv2.resize(
            disparity, (args.width, args.height), interpolation=cv2.INTER_LINEAR
        )
        disparities.append(disparity * args.width / native_width)

    steps = np.repeat(np.eye(4)[None], len(paths), axis=0)
    poses = steps.copy()
    intrinsics = np.repeat(np.eye(3)[None], len(paths), axis=0)
    valid = np.zeros(len(paths), dtype=bool)
    valid[0] = True
    source_indices = np.zeros(len(paths), dtype=np.int32)
    rows = []
    with torch.inference_mode():
        for index in range(1, len(paths)):
            source = max(0, index - args.frame_gap)
            source_indices[index] = source
            pair = torch.cat((tensors[index], tensors[source]))[None].cuda()
            features = encoder(pair)
            axisangle, translation, intermediate = decoder([features])
            transform = transformation_from_parameters(
                axisangle[:, 0], translation[:, 0]
            )[0].cpu().numpy().astype(np.float64)
            camera = intrinsics_head(intermediate, args.width, args.height)[
                0, :3, :3
            ].cpu().numpy().astype(np.float64)
            camera[0, 0] *= correction[0]
            camera[1, 1] *= correction[1]
            camera[0, 2] *= correction[2]
            camera[1, 2] *= correction[3]
            if principal_point_fraction is not None:
                focal = np.sqrt(camera[0, 0] * camera[1, 1])
                camera[0, 0] = focal
                camera[1, 1] = focal
                camera[0, 2] = principal_point_fraction[0] * args.width
                camera[1, 2] = principal_point_fraction[1] * args.height
            if args.motion_solver == "pnp":
                transform, matches, inliers, error, positive = estimate_pnp_pose(
                    images[source], images[index], disparities[source], camera,
                    args.matcher, args.ratio, args.min_inliers,
                    args.ransac_threshold,
                )
                scale = 1.0
            else:
                scale, matches, inliers, error, positive = fit_translation_scale(
                    images[source], images[index], disparities[source], camera,
                    transform[:3, :3], transform[:3, 3], args.ratio,
                    args.max_reprojection,
                )
            accepted = (
                inliers >= args.min_inliers
                and positive >= 0.95
                and error <= args.max_reprojection
                and np.isfinite(scale)
            )
            if accepted:
                if args.motion_solver == "learned":
                    transform[:3, 3] *= scale
                steps[index] = transform
                poses[index] = transform @ poses[source]
                valid[index] = valid[source]
            else:
                poses[index] = poses[index - 1]
            intrinsics[index] = camera
            rows.append({
                "index": index,
                "translation_scale": scale,
                "matches": matches,
                "inliers": inliers,
                "median_reprojection_px": error,
                "positive_depth_fraction": positive,
                "accepted": bool(accepted),
            })
            print(
                f"{index:04d} matches={matches} inliers={inliers} "
                f"reprojection={error:.3f} scale={scale:.5g} accepted={accepted}",
                flush=True,
            )
    intrinsics[0] = intrinsics[1] if len(paths) > 1 else np.eye(3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        poses=poses,
        steps=steps,
        source_indices=source_indices,
        intrinsics=intrinsics,
        valid=valid,
        frame_names=np.asarray([path.name for path in paths]),
        diagnostics=np.asarray(json.dumps(rows)),
        input_contract=np.asarray(
            "stereo RGB video only; learned intrinsics and RGB-disparity motion; no calibration"
        ),
        motion_solver=np.asarray(args.motion_solver),
        matcher=np.asarray(args.matcher),
        intrinsics_correction=correction,
        principal_point_fraction=np.asarray(
            principal_point_fraction if principal_point_fraction is not None else [np.nan, np.nan]
        ),
        network_size=np.asarray([args.height, args.width]),
    )


if __name__ == "__main__":
    main()
