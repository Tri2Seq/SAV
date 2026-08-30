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


def fixed_interior_roi(shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """Return a predeclared interior ROI, independent of prediction error."""
    height, width = shape
    roi_width = round(width * 0.22)
    roi_height = round(height * 0.22)
    x0 = round(width * 0.39)
    y0 = round(height * 0.39)
    return x0, y0, min(x0 + roi_width, width), min(y0 + roi_height, height)


def crop(value: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = roi
    return value[y0:y1, x0:x1]


def save_zoom_comparison(
    clips: list[dict],
    prediction_root: Path,
    reference_root: Path,
    baseline_root: Path | None,
    output: Path,
    prediction_name: str,
    reference_name: str,
    baseline_name: str,
) -> None:
    """Show fixed, non-boundary regions with RGB context and matched errors."""
    selected = clips[:2]
    rows = []
    for clip in selected:
        frame = round((int(clip["frame_count"]) - 1) * 0.5)
        rgb, gt, prediction = frame_data(clip, prediction_root, frame)
        reference = load_prediction(clip, reference_root, frame)
        baseline = None if baseline_root is None else load_prediction(clip, baseline_root, frame)
        rows.append((clip, frame, rgb, gt, baseline, reference, prediction))
    depths = [value for row in rows for value in row[3:] if value is not None]
    vmin, vmax = robust_limits(*depths)
    methods = ([(baseline_name, 4)] if baseline_root is not None else []) + [
        (reference_name, 5), (prediction_name, 6),
    ]
    column_count = 3 + 2 * len(methods)
    figure, axes = plt.subplots(len(rows), column_count, figsize=(3.1 * column_count, 6.2), constrained_layout=True)
    titles = ["RGB + fixed ROI", "RGB crop", "GT crop"] + [name for name, _ in methods] + [f"{name} error" for name, _ in methods]
    for row_index, (clip, frame, rgb, gt, baseline, reference, prediction) in enumerate(rows):
        roi = fixed_interior_roi(gt.shape)
        context = rgb.copy()
        x0, y0, x1, y1 = roi
        cv2.rectangle(context, (x0, y0), (x1, y1), (255, 40, 40), max(round(gt.shape[0] / 180), 2))
        valid = np.isfinite(gt) & (gt > 0)
        method_depths = ([baseline] if baseline is not None else []) + [reference, prediction]
        method_errors = [np.where(valid, np.abs(value - gt), np.nan) for value in method_depths]
        roi_valid = crop(valid, roi)
        error_values = np.concatenate([crop(value, roi)[roi_valid] for value in method_errors])
        error_limit = max(float(np.percentile(error_values, 95)), 1e-6)
        images = [
            (context, {}),
            (crop(rgb, roi), {}),
            (crop(gt, roi), {"cmap": "turbo", "vmin": vmin, "vmax": vmax}),
        ]
        images.extend((crop(value, roi), {"cmap": "turbo", "vmin": vmin, "vmax": vmax}) for value in method_depths)
        images.extend((crop(value, roi), {"cmap": "magma", "vmin": 0, "vmax": error_limit}) for value in method_errors)
        for column, (image, kwargs) in enumerate(images):
            axes[row_index, column].imshow(image, **kwargs)
            clean_axis(axes[row_index, column])
            if row_index == 0:
                axes[row_index, column].set_title(titles[column], fontsize=12, fontweight="bold")
        axes[row_index, 0].set_ylabel(
            f"D{clip['dataset']} K{clip['keyframe']}\nframe {frame}", fontsize=11, fontweight="bold"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=260, bbox_inches="tight")
    plt.close(figure)


def save_temporal_grid(
    clip: dict,
    prediction_root: Path,
    output: Path,
    prediction_name: str,
    reference_root: Path | None = None,
    reference_name: str = "Reference",
    baseline_root: Path | None = None,
    baseline_name: str = "Baseline",
) -> None:
    count = int(clip["frame_count"])
    frames = [round((count - 1) * fraction) for fraction in (0.15, 0.325, 0.5, 0.675, 0.85)]
    rows = [frame_data(clip, prediction_root, frame) for frame in frames]
    references = None if reference_root is None else [load_prediction(clip, reference_root, frame) for frame in frames]
    baselines = None if baseline_root is None else [load_prediction(clip, baseline_root, frame) for frame in frames]
    depth_maps = [item for row in rows for item in row[1:]]
    if references is not None:
        depth_maps.extend(references)
    if baselines is not None:
        depth_maps.extend(baselines)
    vmin, vmax = robust_limits(*depth_maps)
    method_count = 1 + int(references is not None) + int(baselines is not None)
    row_count = 2 + 2 * method_count
    figure, axes = plt.subplots(row_count, len(frames), figsize=(16, 2.15 * row_count), constrained_layout=True)
    labels = ["RGB", "GT depth"]
    method_names = ([baseline_name] if baselines is not None else []) + ([reference_name] if references is not None else []) + [prediction_name]
    labels.extend(method_names + [f"{name} error" for name in method_names])
    for column, (frame, (rgb, gt, prediction)) in enumerate(zip(frames, rows)):
        valid = np.isfinite(gt) & (gt > 0)
        images: list[tuple[np.ndarray, dict]] = [
            (rgb, {}),
            (gt, {"cmap": "turbo", "vmin": vmin, "vmax": vmax}),
        ]
        method_depths = ([baselines[column]] if baselines is not None else []) + ([references[column]] if references is not None else []) + [prediction]
        method_errors = [np.where(valid, np.abs(value - gt), np.nan) for value in method_depths]
        error_limit = max(float(np.nanpercentile(np.concatenate([value[valid] for value in method_errors]), 95)), 1e-6)
        images.extend((value, {"cmap": "turbo", "vmin": vmin, "vmax": vmax}) for value in method_depths)
        images.extend((value, {"cmap": "magma", "vmin": 0, "vmax": error_limit}) for value in method_errors)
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
    baseline_root: Path | None = None,
    baseline_name: str = "Baseline",
) -> None:
    selected = clips[:4]
    rows = []
    for clip in selected:
        frame = round((int(clip["frame_count"]) - 1) * 0.5)
        rows.append((clip, frame, frame_data(clip, prediction_root, frame)))
    references = None if reference_root is None else [load_prediction(clip, reference_root, frame) for clip, frame, _ in rows]
    baselines = None if baseline_root is None else [load_prediction(clip, baseline_root, frame) for clip, frame, _ in rows]
    depth_maps = [item for _, _, row in rows for item in row[1:]]
    if references is not None:
        depth_maps.extend(references)
    if baselines is not None:
        depth_maps.extend(baselines)
    vmin, vmax = robust_limits(*depth_maps)
    method_count = 1 + int(references is not None) + int(baselines is not None)
    column_count = 2 + 2 * method_count
    figure, axes = plt.subplots(len(rows), column_count, figsize=(3.4 * column_count, 2.65 * len(rows)), constrained_layout=True)
    titles = ["RGB", "GT depth"]
    method_names = ([baseline_name] if baselines is not None else []) + ([reference_name] if references is not None else []) + [prediction_name]
    titles.extend(method_names + [f"{name} error" for name in method_names])
    for row_index, (clip, frame, (rgb, gt, prediction)) in enumerate(rows):
        valid = np.isfinite(gt) & (gt > 0)
        images: list[tuple[np.ndarray, dict]] = [(rgb, {}), (gt, {"cmap": "turbo", "vmin": vmin, "vmax": vmax})]
        method_depths = ([baselines[row_index]] if baselines is not None else []) + ([references[row_index]] if references is not None else []) + [prediction]
        method_errors = [np.where(valid, np.abs(value - gt), np.nan) for value in method_depths]
        error_limit = max(float(np.nanpercentile(np.concatenate([value[valid] for value in method_errors]), 95)), 1e-6)
        images.extend((value, {"cmap": "turbo", "vmin": vmin, "vmax": vmax}) for value in method_depths)
        images.extend((value, {"cmap": "magma", "vmin": 0, "vmax": error_limit}) for value in method_errors)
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
    colors = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)[::stride, ::stride][valid]
    if colors.max(initial=0) > 1.0:
        colors = colors / 255.0
    return points, colors


def save_point_cloud_comparison(
    clip: dict,
    prediction_root: Path,
    output: Path,
    prediction_name: str,
    reference_root: Path | None = None,
    reference_name: str = "Reference",
    baseline_root: Path | None = None,
    baseline_name: str = "Baseline",
) -> None:
    frame = round((int(clip["frame_count"]) - 1) * 0.5)
    rgb, gt, prediction = frame_data(clip, prediction_root, frame)
    native_rgb = read_rgb(Path(clip["clip_root"]) / "data" / "left_rectified" / f"{frame:06d}.png")
    native_shape = native_rgb.shape[:2]
    gt_points, gt_colors = point_cloud(gt, rgb, Path(clip["calibration"]), native_shape)
    clouds = [(gt_points, gt_colors, "Ground-truth surface", None)]
    valid = np.isfinite(gt) & (gt > 0)
    error_limit = 1.0
    method_specs = []
    if baseline_root is not None:
        method_specs.append((baseline_name, load_prediction(clip, baseline_root, frame)))
    if reference_root is not None:
        method_specs.append((reference_name, load_prediction(clip, reference_root, frame)))
    method_specs.append((prediction_name, prediction))
    method_errors = [np.where(valid, np.abs(value - gt), np.nan) for _, value in method_specs]
    error_limit = max(float(np.nanpercentile(np.concatenate([value[valid] for value in method_errors]), 95)), 1e-6)
    for (name, method_depth), method_error in zip(method_specs, method_errors):
        method_points, _ = point_cloud(method_depth, rgb, Path(clip["calibration"]), native_shape)
        error_rgb = plt.get_cmap("magma")(np.clip(method_error / error_limit, 0, 1))[..., :3]
        _, method_colors = point_cloud(method_depth, error_rgb, Path(clip["calibration"]), native_shape)
        clouds.append((method_points, method_colors, f"{name}\nerror-coloured", error_limit))
    figure = plt.figure(figsize=(7 * len(clouds), 6), constrained_layout=True)
    gt_lower = np.percentile(gt_points, 1, axis=0)
    gt_upper = np.percentile(gt_points, 99, axis=0)
    for index, (points, colors, title, _) in enumerate(clouds, start=1):
        axis = figure.add_subplot(1, len(clouds), index, projection="3d")
        sample = slice(None, None, max(len(points) // 30000, 1))
        axis.scatter(points[sample, 0], points[sample, 2], -points[sample, 1], c=colors[sample], s=0.35)
        axis.view_init(elev=24, azim=-72)
        axis.set_title(title, fontsize=14, fontweight="bold")
        axis.set_xlabel("X [mm]")
        axis.set_ylabel("Z [mm]")
        axis.set_zlabel("-Y [mm]")
        axis.set_xlim(gt_lower[0], gt_upper[0])
        axis.set_ylim(gt_lower[2], gt_upper[2])
        axis.set_zlim(-gt_upper[1], -gt_lower[1])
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
    parser.add_argument("--baseline-prediction-dir", type=Path)
    parser.add_argument("--baseline-name", default="S3L stage-1 stereo-only")
    parser.add_argument("--output-dir", type=Path, default=Path("figures/s3l_results"))
    args = parser.parse_args()
    clips = json.loads(args.manifest.read_text())["test"]
    save_cross_clip_grid(
        clips, args.prediction_dir, args.output_dir / "cross_clip_grid.png",
        args.prediction_name, args.reference_prediction_dir, args.reference_name,
        args.baseline_prediction_dir, args.baseline_name,
    )
    if args.reference_prediction_dir is not None:
        save_zoom_comparison(
            clips, args.prediction_dir, args.reference_prediction_dir, args.baseline_prediction_dir,
            args.output_dir / "fixed_interior_zoom.png",
            args.prediction_name, args.reference_name, args.baseline_name,
        )
    for clip in clips[:2]:
        clip_id = f"d{clip['dataset']}k{clip['keyframe']}"
        save_temporal_grid(
            clip, args.prediction_dir, args.output_dir / f"{clip_id}_temporal.png",
            args.prediction_name, args.reference_prediction_dir, args.reference_name,
            args.baseline_prediction_dir, args.baseline_name,
        )
    save_point_cloud_comparison(
        clips[0], args.prediction_dir, args.output_dir / "point_cloud_comparison.png",
        args.prediction_name, args.reference_prediction_dir, args.reference_name,
        args.baseline_prediction_dir, args.baseline_name,
    )


if __name__ == "__main__":
    main()
