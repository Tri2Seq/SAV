"""Evaluate whether a relative video-depth prior has a stable usable shape.

Predictions are interpreted as relative inverse depth ``m_t``.  Two oracle gauges
are reported:

* clip gauge: one affine map ``s*m_t+b`` is fitted for the whole video;
* frame gauge: a separate affine map is fitted per frame.

The frame gauge is a representability upper bound.  The gap from frame to clip
quantifies temporal gauge drift, which is the property needed by the proposed
cross-frame metric anchoring mechanism.  Oracle fits are model-selection
diagnostics only and must not be reported as the final GT-free method.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence_root", type=Path, required=True)
    parser.add_argument("--prediction_dir", type=Path, required=True)
    parser.add_argument("--prediction_glob", default="frame_*.npy")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def numeric_key(path: Path):
    numbers = re.findall(r"\d+", path.stem)
    return int(numbers[-1]) if numbers else path.stem


def solve_affine_normal_equations(xs, ys, masks):
    n = 0
    sum_x = 0.0
    sum_y = 0.0
    sum_xx = 0.0
    sum_xy = 0.0
    for x, y, mask in zip(xs, ys, masks):
        xv = x[mask].astype(np.float64)
        yv = y[mask].astype(np.float64)
        n += xv.size
        sum_x += float(xv.sum())
        sum_y += float(yv.sum())
        sum_xx += float(np.dot(xv, xv))
        sum_xy += float(np.dot(xv, yv))
    determinant = sum_xx * n - sum_x * sum_x
    if n < 2 or abs(determinant) < 1e-12:
        return 1.0, 0.0
    scale = (sum_xy * n - sum_x * sum_y) / determinant
    shift = (sum_xx * sum_y - sum_x * sum_xy) / determinant
    return float(scale), float(shift)


def metricize(relative_invdepth, scale, shift):
    inverse_depth = scale * relative_invdepth.astype(np.float64) + shift
    inverse_depth = np.maximum(inverse_depth, 1e-8)
    return inverse_depth.astype(np.float32), (1.0 / inverse_depth).astype(np.float32)


def spatial_metrics(depth, gt_depth, mask):
    error = np.abs(depth[mask] - gt_depth[mask])
    return {
        "mae_mm": float(error.mean()),
        "rmse_mm": float(np.sqrt(np.mean(error * error))),
        "absrel": float(np.mean(error / np.maximum(gt_depth[mask], 1e-6))),
    }


def aggregate(rows):
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in ("mae_mm", "rmse_mm", "absrel")
    }


def temporal_metrics(depths, gt_depths, masks):
    values = []
    for index in range(len(depths) - 1):
        valid = masks[index] & masks[index + 1]
        if not np.any(valid):
            continue
        pred_delta = depths[index + 1][valid] - depths[index][valid]
        gt_delta = gt_depths[index + 1][valid] - gt_depths[index][valid]
        values.append(float(np.mean(np.abs(pred_delta - gt_delta))))
    return {
        "dtce_mm": float(np.mean(values)) if values else float("nan"),
        "dtce_mm_std": float(np.std(values)) if values else float("nan"),
    }


def main() -> None:
    args = parse_args()
    gt_paths = sorted(
        (args.sequence_root / "GT_left" / "depth_maps").glob("*.tiff"),
        key=numeric_key,
    )
    prediction_paths = sorted(
        args.prediction_dir.glob(args.prediction_glob), key=numeric_key
    )
    count = min(len(gt_paths), len(prediction_paths))
    if count == 0:
        raise RuntimeError("No paired predictions and DRENDS ground truth found")

    predictions = []
    gt_depths = []
    gt_invdepths = []
    masks = []
    for gt_path, prediction_path in zip(gt_paths[:count], prediction_paths[:count]):
        gt = tifffile.imread(gt_path).astype(np.float32)
        mask_path = (
            args.sequence_root / "GT_left" / "masks" / f"{gt_path.stem}.png"
        )
        mask = np.asarray(Image.open(mask_path)) > 0
        prediction = np.load(prediction_path).astype(np.float32).squeeze()
        if prediction.shape != gt.shape:
            prediction = cv2.resize(
                prediction, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR
            )
        mask &= np.isfinite(prediction) & (gt > 0)
        predictions.append(prediction)
        gt_depths.append(gt)
        gt_invdepths.append(1.0 / np.maximum(gt, 1e-6))
        masks.append(mask)

    clip_scale, clip_shift = solve_affine_normal_equations(
        predictions, gt_invdepths, masks
    )
    clip_invdepths = []
    clip_depths = []
    clip_rows = []
    for prediction, gt, mask in zip(predictions, gt_depths, masks):
        invdepth, depth = metricize(prediction, clip_scale, clip_shift)
        clip_invdepths.append(invdepth)
        clip_depths.append(depth)
        clip_rows.append(spatial_metrics(depth, gt, mask))

    frame_scales = []
    frame_shifts = []
    frame_depths = []
    frame_rows = []
    for prediction, gt_invdepth, gt, mask in zip(
        predictions, gt_invdepths, gt_depths, masks
    ):
        scale, shift = solve_affine_normal_equations(
            [prediction], [gt_invdepth], [mask]
        )
        _, depth = metricize(prediction, scale, shift)
        frame_scales.append(scale)
        frame_shifts.append(shift)
        frame_depths.append(depth)
        frame_rows.append(spatial_metrics(depth, gt, mask))

    clip_metrics = aggregate(clip_rows)
    clip_metrics.update(temporal_metrics(clip_depths, gt_depths, masks))
    frame_metrics = aggregate(frame_rows)
    frame_metrics.update(temporal_metrics(frame_depths, gt_depths, masks))

    output = {
        "sequence_root": str(args.sequence_root),
        "prediction_dir": str(args.prediction_dir),
        "num_frames": count,
        "diagnostic_only": True,
        "clip_gauge": {
            "scale": clip_scale,
            "shift": clip_shift,
            "metrics": clip_metrics,
        },
        "frame_gauge": {
            "scale_mean": float(np.mean(frame_scales)),
            "scale_std": float(np.std(frame_scales)),
            "shift_mean": float(np.mean(frame_shifts)),
            "shift_std": float(np.std(frame_shifts)),
            "metrics": frame_metrics,
        },
        "clip_to_frame_gap": {
            key: float(clip_metrics[key] - frame_metrics[key])
            for key in ("mae_mm", "rmse_mm", "absrel", "dtce_mm")
        },
        "clip_per_frame": clip_rows,
        "frame_oracle_per_frame": frame_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
