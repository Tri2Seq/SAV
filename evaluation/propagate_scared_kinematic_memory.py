"""Apply fixed-anchor Kinematic Metric Memory to SCARED predictions."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import tarfile
import time
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--raw_keyframe_dir", type=Path)
    parser.add_argument("--relative_pose_file", type=Path)
    parser.add_argument("--prediction_dir", type=Path, required=True)
    parser.add_argument("--anchor_dir", type=Path)
    parser.add_argument("--anchor_confidence", type=Path)
    parser.add_argument("--track_file", type=Path)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--innovation_scale", type=float, default=0.75)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--hold_current", action="store_true")
    parser.add_argument("--anchor_stride", type=int, default=0)
    parser.add_argument("--save_stride", type=int, default=1)
    parser.add_argument("--calibration_scale", type=float)
    parser.add_argument(
        "--intrinsics_mode", choices=("calibrated", "canonical"), default="calibrated"
    )
    parser.add_argument("--canonical_focal_ratio", type=float, default=0.8)
    return parser.parse_args()


def matrix(calibration: dict, name: str) -> np.ndarray:
    item = calibration[name]
    return np.asarray(item["data"], dtype=np.float64).reshape(
        item["rows"], item["cols"]
    )


def transform(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate(
        [points, np.ones((len(points), 1), dtype=points.dtype)], axis=1
    )
    return (pose @ homogeneous.T).T[:, :3]


def sample_grid(
    values: np.ndarray, x: np.ndarray, y: np.ndarray
) -> np.ndarray:
    height, width = values.shape
    inside = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    x = np.clip(x, 0, width - 1)
    y = np.clip(y, 0, height - 1)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = x - x0
    wy = y - y0
    result = (
        values[y0, x0] * (1 - wx) * (1 - wy)
        + values[y0, x1] * wx * (1 - wy)
        + values[y1, x0] * (1 - wx) * wy
        + values[y1, x1] * wx * wy
    )
    result[~inside] = 0
    return result


def load_poses(path: Path, count: int) -> list[np.ndarray]:
    poses = []
    with tarfile.open(path, "r:gz") as archive:
        for index in range(count):
            member = archive.extractfile(f"frame_data{index:06d}.json")
            if member is None:
                raise RuntimeError(f"Missing pose {index}")
            poses.append(
                np.asarray(
                    json.loads(member.read())["camera-pose"],
                    dtype=np.float64,
                )
            )
    return poses


def main() -> None:
    args = parse_args()
    anchor_dir = args.anchor_dir or args.prediction_dir
    sample_disparity = np.load(
        anchor_dir / "disparity_00000.npy"
    ).squeeze()
    height, width = sample_disparity.shape
    left_paths = sorted(
        [
            *(args.keyframe_dir / "data" / "left_rectified").glob("*.png"),
            *(args.keyframe_dir / "data" / "left_rectified").glob("*.jpg"),
        ]
    )[: args.max_frames]
    if len(left_paths) < args.max_frames:
        raise ValueError("Fewer left images than max_frames")
    import cv2

    native = cv2.imread(str(left_paths[0]), cv2.IMREAD_GRAYSCALE)
    if native is None:
        raise IOError(f"Could not read {left_paths[0]}")
    native_height, native_width = native.shape
    scale_x = width / native_width
    scale_y = height / native_height
    if args.calibration_scale is not None and not (
        np.isclose(args.calibration_scale, scale_x)
        and np.isclose(args.calibration_scale, scale_y)
    ):
        raise ValueError(
            "calibration_scale does not match prediction/image dimensions: "
            f"manual={args.calibration_scale}, derived=({scale_x}, {scale_y})"
        )
    if args.intrinsics_mode == "canonical":
        focal_x = focal_y = args.canonical_focal_ratio * width
        cx, cy = (width - 1) / 2, (height - 1) / 2
        depth_to_disparity = focal_x
        rectification = np.eye(3)
    else:
        calibration = json.loads(
            (args.keyframe_dir / "stereo_calib.json").read_text()
        )
        projection = matrix(calibration, "P1")
        rectification = matrix(calibration, "R1")
        focal_x = projection[0, 0] * scale_x
        focal_y = projection[1, 1] * scale_y
        cx = projection[0, 2] * scale_x
        cy = projection[1, 2] * scale_y
        depth_to_disparity = -matrix(calibration, "P2")[0, 3] * scale_x

    relative_poses = None
    pose_valid = np.ones(args.max_frames, dtype=bool)
    if args.relative_pose_file is not None:
        if args.anchor_stride:
            raise ValueError("--relative_pose_file currently requires anchor_stride=0")
        pose_data = np.load(args.relative_pose_file)
        relative_poses = pose_data["poses"].astype(np.float64)
        pose_valid = pose_data["valid"].astype(bool)
        if len(relative_poses) < args.max_frames:
            raise ValueError("Relative pose file has fewer than max_frames poses")
        if "frame_names" in pose_data:
            saved_names = pose_data["frame_names"][: args.max_frames].astype(str)
            image_names = np.asarray([path.name for path in left_paths])
            if not np.array_equal(saved_names, image_names):
                raise ValueError("Relative pose frame_names do not match images")
        poses = [np.eye(4, dtype=np.float64) for _ in range(args.max_frames)]
    else:
        if args.raw_keyframe_dir is None:
            raise ValueError(
                "--raw_keyframe_dir is required without --relative_pose_file"
            )
        poses = load_poses(
            args.raw_keyframe_dir / "data/frame_data.tar.gz",
            args.max_frames,
        )
    rectification_pose = np.eye(4, dtype=np.float64)
    rectification_pose[:3, :3] = rectification
    rectification_inverse = np.linalg.inv(rectification_pose)
    track_data = np.load(args.track_file) if args.track_file else None

    def load_anchor(index: int):
        disparity = np.load(
            anchor_dir / f"disparity_{index:05d}.npy"
        ).astype(np.float64).squeeze()
        confidence = (
            np.load(args.anchor_confidence).astype(np.float64).squeeze()
            if args.anchor_confidence is not None
            else np.ones_like(disparity)
        )
        anchor_height, anchor_width = disparity.shape
        yy, xx = np.mgrid[:anchor_height, :anchor_width]
        valid = np.isfinite(disparity) & (disparity > 0)
        depth = depth_to_disparity / disparity[valid]
        points_rectified = np.stack(
            [
                (xx[valid] - cx) * depth / focal_x,
                (yy[valid] - cy) * depth / focal_y,
                depth,
            ],
            axis=1,
        )
        return (
            points_rectified,
            np.stack((xx[valid], yy[valid]), axis=1),
            confidence[valid],
            anchor_height,
            anchor_width,
        )

    points_keyframe, source_pixels, source_confidence, height, width = (
        load_anchor(0)
    )
    query_points_keyframe = None
    source_grid = None
    if track_data is not None:
        import cv2

        queries = track_data["queries"].astype(np.float32)
        anchor = np.load(
            anchor_dir / "disparity_00000.npy"
        ).astype(np.float32).squeeze()
        query_disparity = cv2.remap(
            anchor,
            queries[:, 0][None],
            queries[:, 1][None],
            interpolation=cv2.INTER_LINEAR,
        )[0]
        query_valid = query_disparity > 0
        query_depth = depth_to_disparity / np.maximum(query_disparity, 1e-6)
        query_rectified = np.stack(
            [
                (queries[:, 0] - cx) * query_depth / focal_x,
                (queries[:, 1] - cy) * query_depth / focal_y,
                query_depth,
            ],
            axis=1,
        )
        query_points_keyframe = query_rectified
        grid_size = int(track_data["grid_size"])
        grid_x = (
            (source_pixels[:, 0] - queries[:, 0].min())
            / (queries[:, 0].max() - queries[:, 0].min())
            * (grid_size - 1)
        ).astype(np.float32)
        grid_y = (
            (source_pixels[:, 1] - queries[:, 1].min())
            / (queries[:, 1].max() - queries[:, 1].min())
            * (grid_size - 1)
        ).astype(np.float32)
        source_grid = (grid_x, grid_y)
    points_keyframe_cuda = None
    source_confidence_cuda = None
    if args.device == "cuda":
        import torch
        from kmm_triton import render_zbuffer, render_zbuffer_with_offsets

        points_keyframe_cuda = torch.as_tensor(
            points_keyframe,
            dtype=torch.float32,
            device="cuda",
        )
        source_confidence_cuda = torch.as_tensor(
            source_confidence,
            dtype=torch.float32,
            device="cuda",
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_manifest = {
        "command": shlex.join(sys.argv),
        "keyframe_dir": str(args.keyframe_dir.resolve()),
        "prediction_dir": str(args.prediction_dir.resolve()),
        "anchor_dir": str(anchor_dir.resolve()),
        "relative_pose_file": (
            str(args.relative_pose_file.resolve())
            if args.relative_pose_file is not None
            else None
        ),
        "raw_keyframe_dir": (
            str(args.raw_keyframe_dir.resolve())
            if args.raw_keyframe_dir is not None
            else None
        ),
        "innovation_scale": args.innovation_scale,
        "intrinsics_mode": args.intrinsics_mode,
        "canonical_focal_ratio": args.canonical_focal_ratio,
        "scale_x": scale_x,
        "scale_y": scale_y,
        "focal_x": focal_x,
        "focal_y": focal_y,
        "cx": cx,
        "cy": cy,
        "frame_names": [path.name for path in left_paths],
    }
    (args.output_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2) + "\n"
    )
    loop_start = time.perf_counter()
    for index, pose in enumerate(poses):
        anchor_index = (
            index // args.anchor_stride * args.anchor_stride
            if args.anchor_stride
            else 0
        )
        if args.anchor_stride and index > 0 and index == anchor_index:
            (
                points_keyframe,
                source_pixels,
                source_confidence,
                height,
                width,
            ) = load_anchor(anchor_index)
            if points_keyframe_cuda is not None:
                points_keyframe_cuda = torch.as_tensor(
                    points_keyframe,
                    dtype=torch.float32,
                    device="cuda",
                )
                source_confidence_cuda = torch.as_tensor(
                    source_confidence,
                    dtype=torch.float32,
                    device="cuda",
                )
        current_index = anchor_index if args.hold_current else index
        current = np.load(
            args.prediction_dir / f"disparity_{current_index:05d}.npy"
        ).astype(np.float32).squeeze()
        if current.shape != (height, width):
            current_height, current_width = current.shape
            current = cv2.resize(
                current,
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            ) * (width / current_width)
        if not pose_valid[index]:
            output = current.copy()
            coverage = 0.0
            if index % args.save_stride == 0 or index == len(poses) - 1:
                np.save(
                    args.output_dir / f"disparity_{index:05d}.npy",
                    output,
                )
            print(f"{index:04d} coverage=0.0000 fallback=invalid_pose", flush=True)
            continue
        current_pose = (
            relative_poses[index]
            if relative_poses is not None
            else rectification_pose
            @ pose
            @ np.linalg.inv(poses[anchor_index])
            @ rectification_inverse
        )
        point_offsets = None
        if track_data is not None:
            import cv2

            query_current = transform(query_points_keyframe, current_pose)
            rigid_tracks = np.stack(
                [
                    focal_x * query_current[:, 0] / query_current[:, 2] + cx,
                    focal_y * query_current[:, 1] / query_current[:, 2] + cy,
                ],
                axis=1,
            )
            residual = (
                track_data["tracks"][index].astype(np.float32)
                - rigid_tracks.astype(np.float32)
            )
            visible = track_data["visibility"][index].astype(np.float32)
            visible *= query_valid
            finite_residual = np.isfinite(residual).all(axis=1)
            visible *= finite_residual
            residual[~finite_residual] = 0
            residual *= visible[:, None]
            residual_grid = residual.reshape(grid_size, grid_size, 2)
            point_offsets = np.stack(
                [
                    sample_grid(
                        residual_grid[..., axis],
                        source_grid[0],
                        source_grid[1],
                    )
                    for axis in range(2)
                ],
                axis=1,
            )
        if points_keyframe_cuda is not None:
            pose_cuda = torch.as_tensor(
                current_pose,
                dtype=torch.float32,
                device="cuda",
            )
            points_current = (
                points_keyframe_cuda @ pose_cuda[:3, :3].T
                + pose_cuda[:3, 3]
            )
            if point_offsets is None:
                zbuffer = render_zbuffer(
                    points_current,
                    height,
                    width,
                    focal_x,
                    cx,
                    cy,
                    focal_y=focal_y,
                )
            else:
                offsets_cuda = torch.as_tensor(
                    point_offsets,
                    dtype=torch.float32,
                    device="cuda",
                )
                zbuffer = render_zbuffer_with_offsets(
                    points_current,
                    offsets_cuda,
                    height,
                    width,
                    focal_x,
                    cx,
                    cy,
                    focal_y=focal_y,
                )
            propagated = torch.isfinite(zbuffer)
            projected_confidence = 1.0
            if args.anchor_confidence is not None:
                u0 = torch.floor(
                    focal_x * points_current[:, 0] / points_current[:, 2] + cx
                ).long()
                v0 = torch.floor(
                    focal_y * points_current[:, 1] / points_current[:, 2] + cy
                ).long()
                confidence_buffer = torch.zeros(
                    height * width,
                    dtype=torch.float32,
                    device="cuda",
                )
                for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
                    u, v = u0 + du, v0 + dv
                    inside = (
                        (points_current[:, 2] > 0)
                        & (u >= 0)
                        & (u < width)
                        & (v >= 0)
                        & (v < height)
                    )
                    pixel = v[inside] * width + u[inside]
                    nearest = (
                        points_current[inside, 2]
                        == zbuffer.reshape(-1)[pixel]
                    )
                    confidence_buffer.scatter_reduce_(
                        0,
                        pixel[nearest],
                        source_confidence_cuda[inside][nearest],
                        reduce="amax",
                    )
                projected_confidence = confidence_buffer.view(
                    height, width
                )[propagated]
            output = torch.as_tensor(current, device="cuda")
            output[propagated] += (
                args.innovation_scale
                * projected_confidence
                * (
                    depth_to_disparity / zbuffer[propagated]
                    - output[propagated]
                )
            )
            output = output.cpu().numpy()
            coverage = propagated.float().mean().item()
        else:
            points_current = transform(points_keyframe, current_pose)
            z = points_current[:, 2]
            u = focal_x * points_current[:, 0] / z + cx
            v = focal_y * points_current[:, 1] / z + cy
            if point_offsets is not None:
                u += point_offsets[:, 0]
                v += point_offsets[:, 1]
            zbuffer = np.full((height, width), np.inf, dtype=np.float64)
            confidence_buffer = np.zeros((height, width), dtype=np.float64)
            finite = np.isfinite(u) & np.isfinite(v) & (z > 0)
            u0 = np.floor(np.where(finite, u, -1)).astype(np.int64)
            v0 = np.floor(np.where(finite, v, -1)).astype(np.int64)
            for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
                ui, vi = u0 + du, v0 + dv
                inside = (
                    finite
                    & (ui >= 0)
                    & (ui < width)
                    & (vi >= 0)
                    & (vi < height)
                )
                np.minimum.at(zbuffer, (vi[inside], ui[inside]), z[inside])
            for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
                ui, vi = u0 + du, v0 + dv
                inside = (
                    finite
                    & (ui >= 0)
                    & (ui < width)
                    & (vi >= 0)
                    & (vi < height)
                )
                nearest = inside.copy()
                nearest[inside] &= z[inside] == zbuffer[vi[inside], ui[inside]]
                np.maximum.at(
                    confidence_buffer,
                    (vi[nearest], ui[nearest]),
                    source_confidence[nearest],
                )
            propagated = np.isfinite(zbuffer)
            output = current.copy()
            output[propagated] += (
                args.innovation_scale
                * confidence_buffer[propagated]
                * (
                    depth_to_disparity / zbuffer[propagated]
                    - current[propagated]
                )
            ).astype(np.float32)
            coverage = propagated.mean()
        if index % args.save_stride == 0 or index == len(poses) - 1:
            np.save(
                args.output_dir / f"disparity_{index:05d}.npy",
                output,
            )
            print(f"{index:04d} coverage={coverage:.4f}", flush=True)
    if points_keyframe_cuda is not None:
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - loop_start
        print(
            f"processed_fps={len(poses) / elapsed:.2f} "
            f"elapsed={elapsed:.3f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
