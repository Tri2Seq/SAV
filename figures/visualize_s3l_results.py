#!/usr/bin/env python3
"""Create reproducible S3L qualitative, temporal, and 3D result figures.

Frames are selected at fixed relative positions in each clip. The script never
uses ground-truth error to choose examples, which keeps the qualitative protocol
independent of the reported metric values.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_depth(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    return image.astype(np.float32)


def resize_depth(depth: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return cv2.resize(depth, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)


def robust_limits(*depths: np.ndarray) -> tuple[float, float]:
    valid = np.concatenate([d[np.isfinite(d) & (d > 0)] for d in depths])
    return float(np.percentile(valid, 2)), float(np.percentile(valid, 98))


def frame_data(clip: dict, prediction_dir: Path, frame: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = Path(clip["clip_root"]) / "data"
    rgb = read_rgb(data / "left_rectified" / f"{frame:06d}.png")
    gt = read_depth(data / "depthmap_rectified" / f"{frame:06d}.png")
    prediction = np.load(prediction_dir / f"d{clip['dataset']}k{clip['keyframe']}" / f"{frame:06d}.npy").astype(np.float32)
    gt = resize_depth(gt, prediction.shape)
    rgb = cv2.resize(rgb, (prediction.shape[1], prediction.shape[0]), interpolation=cv2.INTER_AREA)
    return rgb, gt, prediction


def clean_axis(axis: plt.Axes) -> None:
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def save_temporal_grid(clip: dict, prediction_root: Path, output: Path) -> None:
    count = int(clip["frame_count"])
    frames = [round((count - 1) * fraction) for fraction in (0.15, 0.325, 0.5, 0.675, 0.85)]
    rows = [frame_data(clip, prediction_root, frame) for frame in frames]
    vmin, vmax = robust_limits(*(item for row in rows for item in row[1:]))
    figure, axes = plt.subplots(4, len(frames), figsize=(16, 9), constrained_layout=True)
    labels = ("RGB", "GT depth", "S3L depth", "Absolute error")
    for column, (frame, (rgb, gt, prediction)) in enumerate(zip(frames, rows)):
        valid = np.isfinite(gt) & (gt > 0)
        error = np.where(valid, np.abs(prediction - gt), np.nan)
        axes[0, column].imshow(rgb)
        axes[1, column].imshow(gt, cmap="turbo", vmin=vmin, vmax=vmax)
        axes[2, column].imshow(prediction, cmap="turbo", vmin=vmin, vmax=vmax)
        axes[3, column].imshow(error, cmap="magma", vmin=0, vmax=np.nanpercentile(error, 95))
        axes[0, column].set_title(f"frame {frame}", fontsize=12)
        for row_index in range(4):
            clean_axis(axes[row_index, column])
            if column == 0:
                axes[row_index, column].set_ylabel(labels[row_index], fontsize=13, fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)


def save_cross_clip_grid(clips: list[dict], prediction_root: Path, output: Path) -> None:
    selected = clips[:4]
    rows = []
    for clip in selected:
        frame = round((int(clip["frame_count"]) - 1) * 0.5)
        rows.append((clip, frame, frame_data(clip, prediction_root, frame)))
    vmin, vmax = robust_limits(*(item for _, _, row in rows for item in row[1:]))
    figure, axes = plt.subplots(len(rows), 4, figsize=(14, 10), constrained_layout=True)
    titles = ("RGB", "GT depth", "S3L depth", "Absolute error")
    for row_index, (clip, frame, (rgb, gt, prediction)) in enumerate(rows):
        valid = np.isfinite(gt) & (gt > 0)
        error = np.where(valid, np.abs(prediction - gt), np.nan)
        images = (rgb, gt, prediction, error)
        for column, image in enumerate(images):
            kwargs = {}
            if column in (1, 2):
                kwargs = {"cmap": "turbo", "vmin": vmin, "vmax": vmax}
            elif column == 3:
                kwargs = {"cmap": "magma", "vmin": 0, "vmax": np.nanpercentile(error, 95)}
            axes[row_index, column].imshow(image, **kwargs)
            clean_axis(axes[row_index, column])
            if row_index == 0:
                axes[row_index, column].set_title(titles[column], fontsize=13, fontweight="bold")
            if column == 0:
                axes[row_index, column].set_ylabel(
                    f"D{clip['dataset']} K{clip['keyframe']}\nframe {frame}", fontsize=11
                )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)


def point_cloud(
    depth: np.ndarray,
    rgb: np.ndarray,
    calibration: Path,
    native_shape: tuple[int, int],
    stride: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    payload = json.loads(calibration.read_text())
    p1 = np.asarray(payload["P1"]["data"], dtype=np.float64).reshape(3, 4)
    h, w = depth.shape
    sx, sy = w / native_shape[1], h / native_shape[0]
    fx, fy = p1[0, 0] * sx, p1[1, 1] * sy
    cx, cy = p1[0, 2] * sx, p1[1, 2] * sy
    rows, cols = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[::stride, ::stride]
    valid = np.isfinite(z) & (z > 0)
    x = (cols - cx) * z / fx
    y = (rows - cy) * z / fy
    points = np.stack((x, y, z), axis=-1)[valid]
    colors = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)[::stride, ::stride][valid] / 255.0
    return points, colors


def save_point_cloud_comparison(clip: dict, prediction_root: Path, output: Path) -> None:
    frame = round((int(clip["frame_count"]) - 1) * 0.5)
    rgb, gt, prediction = frame_data(clip, prediction_root, frame)
    native_rgb = read_rgb(Path(clip["clip_root"]) / "data" / "left_rectified" / f"{frame:06d}.png")
    native_shape = native_rgb.shape[:2]
    gt_points, gt_colors = point_cloud(gt, rgb, Path(clip["calibration"]), native_shape)
    pred_points, pred_colors = point_cloud(prediction, rgb, Path(clip["calibration"]), native_shape)
    figure = plt.figure(figsize=(14, 6), constrained_layout=True)
    for index, (points, colors, title) in enumerate(
        ((gt_points, gt_colors, "Ground-truth surface"), (pred_points, pred_colors, "S3L reconstructed surface")), start=1
    ):
        axis = figure.add_subplot(1, 2, index, projection="3d")
        sample = slice(None, None, max(len(points) // 30000, 1))
        axis.scatter(points[sample, 0], points[sample, 2], -points[sample, 1], c=colors[sample], s=0.35)
        axis.view_init(elev=24, azim=-72)
        axis.set_title(title, fontsize=14, fontweight="bold")
        axis.set_xlabel("X [mm]")
        axis.set_ylabel("Z [mm]")
        axis.set_zlabel("-Y [mm]")
        axis.set_box_aspect((1, 1.4, 0.8))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("splits/s3l_scared_local.json"))
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("figures/s3l_results"))
    args = parser.parse_args()
    clips = json.loads(args.manifest.read_text())["test"]
    save_cross_clip_grid(clips, args.prediction_dir, args.output_dir / "cross_clip_grid.png")
    for clip in clips[:2]:
        clip_id = f"d{clip['dataset']}k{clip['keyframe']}"
        save_temporal_grid(clip, args.prediction_dir, args.output_dir / f"{clip_id}_temporal.png")
    save_point_cloud_comparison(clips[0], args.prediction_dir, args.output_dir / "point_cloud_comparison.png")


if __name__ == "__main__":
    main()
