"""Evaluate metric depth predictions with the DRENDS spatial and DTCE protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image

from evaluate_video_prior import (
    aggregate,
    numeric_key,
    solve_affine_normal_equations,
    spatial_metrics,
    temporal_metrics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence_root", type=Path, required=True)
    parser.add_argument("--prediction_dir", type=Path, required=True)
    parser.add_argument("--prediction_glob", default="depth_*.npy")
    parser.add_argument(
        "--prediction_type", choices=("depth", "disparity"), default="depth"
    )
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--disparity_scale", type=float, default=1.0)
    parser.add_argument(
        "--fixed_alignment_from",
        type=Path,
        help="Result JSON whose sequence affine is reused as a common gauge.",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    depth_to_disparity = None
    if args.prediction_type == "disparity":
        if args.calibration is None:
            raise ValueError("--calibration is required for disparity predictions")
        calibration = json.loads(args.calibration.read_text())
        focal_px = float(calibration["left_P"][0][0])
        baseline_mm = (
            -float(calibration["right_P"][0][3]) / focal_px * 1000.0
        )
        depth_to_disparity = focal_px * baseline_mm
    gt_paths = sorted(
        (args.sequence_root / "GT_left" / "depth_maps").glob("*.tiff"),
        key=numeric_key,
    )
    prediction_paths = sorted(
        args.prediction_dir.glob(args.prediction_glob), key=numeric_key
    )
    count = min(len(gt_paths), len(prediction_paths))
    if count == 0:
        raise RuntimeError("No paired metric predictions and DRENDS GT found")

    predictions = []
    gt_depths = []
    masks = []
    rows = []
    for gt_path, prediction_path in zip(gt_paths[:count], prediction_paths[:count]):
        gt = tifffile.imread(gt_path).astype(np.float32)
        mask = np.asarray(
            Image.open(
                args.sequence_root / "GT_left" / "masks" / f"{gt_path.stem}.png"
            )
        ) > 0
        if prediction_path.suffix == ".npy":
            prediction = np.load(prediction_path).astype(np.float32).squeeze()
        else:
            prediction = np.asarray(Image.open(prediction_path)).astype(np.float32)
        if args.prediction_type == "disparity":
            prediction /= args.disparity_scale
        if prediction.shape != gt.shape:
            prediction = cv2.resize(
                prediction,
                (gt.shape[1], gt.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        if depth_to_disparity is not None:
            prediction = depth_to_disparity / np.maximum(prediction, 1e-6)
        mask &= np.isfinite(prediction) & (prediction > 0) & (gt > 0)
        predictions.append(prediction)
        gt_depths.append(gt)
        masks.append(mask)
        rows.append(spatial_metrics(prediction, gt, mask))

    metrics = aggregate(rows)
    metrics.update(temporal_metrics(predictions, gt_depths, masks))
    alignment_scale, alignment_shift = solve_affine_normal_equations(
        predictions, gt_depths, masks
    )
    aligned_predictions = [
        (alignment_scale * prediction + alignment_shift).astype(np.float32)
        for prediction in predictions
    ]
    aligned_rows = [
        spatial_metrics(prediction, gt, mask)
        for prediction, gt, mask in zip(aligned_predictions, gt_depths, masks)
    ]
    aligned_metrics = aggregate(aligned_rows)
    aligned_metrics.update(
        temporal_metrics(aligned_predictions, gt_depths, masks)
    )
    fixed_alignment = None
    if args.fixed_alignment_from is not None:
        reference = json.loads(args.fixed_alignment_from.read_text())
        reference_alignment = reference["sequence_depth_alignment"]
        fixed_scale = float(reference_alignment["scale"])
        fixed_shift = float(reference_alignment["shift"])
        fixed_predictions = [
            (fixed_scale * prediction + fixed_shift).astype(np.float32)
            for prediction in predictions
        ]
        fixed_rows = [
            spatial_metrics(prediction, gt, mask)
            for prediction, gt, mask in zip(
                fixed_predictions, gt_depths, masks
            )
        ]
        fixed_metrics = aggregate(fixed_rows)
        fixed_metrics.update(
            temporal_metrics(fixed_predictions, gt_depths, masks)
        )
        fixed_alignment = {
            "source": str(args.fixed_alignment_from),
            "scale": fixed_scale,
            "shift": fixed_shift,
            "metrics": fixed_metrics,
            "per_frame": fixed_rows,
        }
    output = {
        "sequence_root": str(args.sequence_root),
        "prediction_dir": str(args.prediction_dir),
        "num_frames": count,
        "is_metric": True,
        "prediction_type": args.prediction_type,
        "metrics": metrics,
        "sequence_depth_alignment": {
            "scale": alignment_scale,
            "shift": alignment_shift,
            "metrics": aligned_metrics,
        },
        "per_frame": rows,
        "aligned_per_frame": aligned_rows,
    }
    if fixed_alignment is not None:
        output["fixed_sequence_depth_alignment"] = fixed_alignment
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
