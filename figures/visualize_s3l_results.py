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


def load_prediction(clip: dict, prediction_dir: Path, frame: int) -> np.ndarray:
    return np.load(
        prediction_dir / f"d{clip['dataset']}k{clip['keyframe']}" / f"{frame:06d}.npy"
    ).astype(np.float32)


def clean_axis(axis: plt.Axes) -> None:
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def save_temporal_grid(
    clip: dict,
    prediction_root: Path,
    output: Path,
    prediction_name: str,
    reference_root: Path | None = None,
    reference_name: str = "Reference",
) -> None:
    count = int(clip["frame_count"])
    frames = [round((count - 1) * fraction) for fraction in (0.15, 0.325, 0.5, 0.675, 0.85)]
    rows = [frame_data(clip, prediction_root, frame) for frame in frames]
    references = None if reference_root is None else [load_prediction(clip, reference_root, frame) for frame in frames]
    depth_maps = [item for row in rows for item in row[1:]]
    if references is not None:
        depth_maps.extend(references)
    vmin, vmax = robust_limits(*depth_maps)
    row_count = 6 if references is not None else 4
    figure, axes = plt.subplots(row_count, len(frames), figsize=(16, 2.15 * row_count), constrained_layout=True)
    labels = ["RGB", "GT depth"]
    if references is not None:
        labels.extend((reference_name, prediction_name, f"{reference_name} error", f"{prediction_name} error"))
    else:
        labels.extend((prediction_name, "Absolute error"))
    for column, (frame, (rgb, gt, prediction)) in enumerate(zip(frames, rows)):
        valid = np.isfinite(gt) & (gt > 0)
        error = np.where(valid, np.abs(prediction - gt), np.nan)
        images: list[tuple[np.ndarray, dict]] = [
            (rgb, {}),
            (gt, {"cmap": "turbo", "vmin": vmin, "vmax": vmax}),
        ]
        if references is not None:
            reference = references[column]
            reference_error = np.where(valid, np.abs(reference - gt), np.nan)
            error_limit = np.nanpercentile(np.concatenate((reference_error[valid], error[valid])), 95)
            images.extend((
                (reference, {"cmap": "turbo", "vmin": vmin, "vmax": vmax}),
                (prediction, {"cmap": "turbo", "vmin": vmin, "vmax": vmax}),
                (reference_error, {"cmap": "magma", "vmin": 0, "vmax": error_limit}),
                (error, {"cmap": "magma", "vmin": 0, "vmax": error_limit}),
            ))
        else:
            images.extend((
                (prediction, {"cmap": "turbo", "vmin": vmin, "vmax": vmax}),
                (error, {"cmap": "magma", "vmin": 0, "vmax": np.nanpercentile(error, 95)}),
            ))
        for row_index, (image, kwargs) in enumerate(images):
            axes[row_index, column].imshow(image, **kwargs)
        axes[0, column].set_title(f"frame {frame}", fontsize=12)
        for row_index in range(row_count):
            clean_axis(axes[row_index, column])
            if column == 0:
                axes[row_index, column].set_ylabel(labels[row_index], fontsize=13, fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=240, bbox_inches="tight")
    plt.close(figure)


def save_cross_clip_grid(
    clips: list[dict],
    prediction_root: Path,
    output: Path,
    prediction_name: str,
    reference_root: Path | None = None,
    reference_name: str = "Reference",
) -> None:
    selected = clips[:4]
    rows = []
    for clip in selected:
        frame = round((int(clip["frame_count"]) - 1) * 0.5)
        rows.append((clip, frame, frame_data(clip, prediction_root, frame)))
    references = None if reference_root is None else [load_prediction(clip, reference_root, frame) for clip, frame, _ in rows]
    depth_maps = [item for _, _, row in rows for item in row[1:]]
    if references is not None:
        depth_maps.extend(references)
    vmin, vmax = robust_limits(*depth_maps)
    column_count = 6 if references is not None else 4
    figure, axes = plt.subplots(len(rows), column_count, figsize=(3.4 * column_count, 2.65 * len(rows)), constrained_layout=True)
    titles = ["RGB", "GT depth"]
    if references is not None:
        titles.extend((reference_name, prediction_name, f"{reference_name} error", f"{prediction_name} error"))
    else:
        titles.extend((prediction_name, "Absolute error"))
    for row_index, (clip, frame, (rgb, gt, prediction)) in enumerate(rows):
        valid = np.isfinite(gt) & (gt > 0)
        error = np.where(valid, np.abs(prediction - gt), np.nan)
        images: list[tuple[np.ndarray, dict]] = [(rgb, {}), (gt, {"cmap": "turbo", "vmin": vmin, "vmax": vmax})]
        if references is not None:
            reference = references[row_index]
            reference_error = np.where(valid, np.abs(reference - gt), np.nan)
            error_limit = np.nanpercentile(np.concatenate((reference_error[valid], error[valid])), 95)
            images.extend((
                (reference, {"cmap": "turbo", "vmin": vmin, "vmax": vmax}),
                (prediction, {"cmap": "turbo", "vmin": vmin, "vmax": vmax}),
                (reference_error, {"cmap": "magma", "vmin": 0, "vmax": error_limit}),
                (error, {"cmap": "magma", "vmin": 0, "vmax": error_limit}),
            ))
        else:
            images.extend((
                (prediction, {"cmap": "turbo", "vmin": vmin, "vmax": vmax}),
                (error, {"cmap": "magma", "vmin": 0, "vmax": np.nanpercentile(error, 95)}),
            ))
        for column, (image, kwargs) in enumerate(images):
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


def save_point_cloud_comparison(
    clip: dict,
    prediction_root: Path,
    output: Path,
    prediction_name: str,
    reference_root: Path | None = None,
    reference_name: str = "Reference",
) -> None:
    frame = round((int(clip["frame_count"]) - 1) * 0.5)
    rgb, gt, prediction = frame_data(clip, prediction_root, frame)
    native_rgb = read_rgb(Path(clip["clip_root"]) / "data" / "left_rectified" / f"{frame:06d}.png")
    native_shape = native_rgb.shape[:2]
    gt_points, gt_colors = point_cloud(gt, rgb, Path(clip["calibration"]), native_shape)
    pred_points, pred_colors = point_cloud(prediction, rgb, Path(clip["calibration"]), native_shape)
    clouds = [(gt_points, gt_colors, "Ground-truth surface")]
    if reference_root is not None:
        reference = load_prediction(clip, reference_root, frame)
        reference_points, reference_colors = point_cloud(reference, rgb, Path(clip["calibration"]), native_shape)
        clouds.append((reference_points, reference_colors, reference_name))
    clouds.append((pred_points, pred_colors, prediction_name))
    figure = plt.figure(figsize=(7 * len(clouds), 6), constrained_layout=True)
    for index, (points, colors, title) in enumerate(clouds, start=1):
        axis = figure.add_subplot(1, len(clouds), index, projection="3d")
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
    parser.add_argument("--prediction-name", default="S3L stage-3 mono-temporal")
    parser.add_argument("--reference-prediction-dir", type=Path)
    parser.add_argument("--reference-name", default="S3L stage-2 stereo-temporal")
    parser.add_argument("--output-dir", type=Path, default=Path("figures/s3l_results"))
    args = parser.parse_args()
    clips = json.loads(args.manifest.read_text())["test"]
    save_cross_clip_grid(
        clips, args.prediction_dir, args.output_dir / "cross_clip_grid.png",
        args.prediction_name, args.reference_prediction_dir, args.reference_name,
    )
    for clip in clips[:2]:
        clip_id = f"d{clip['dataset']}k{clip['keyframe']}"
        save_temporal_grid(
            clip, args.prediction_dir, args.output_dir / f"{clip_id}_temporal.png",
            args.prediction_name, args.reference_prediction_dir, args.reference_name,
        )
    save_point_cloud_comparison(
        clips[0], args.prediction_dir, args.output_dir / "point_cloud_comparison.png",
        args.prediction_name, args.reference_prediction_dir, args.reference_name,
    )


if __name__ == "__main__":
    main()
