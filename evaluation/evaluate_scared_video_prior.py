"""Oracle diagnostic for relative video-depth priors on reliable SCARED clips.

Only an early keyframe neighbourhood should be passed to this script. Results are
reported separately for offsets 0--19 and 20--39 so warped-GT decay is visible
rather than hidden by pooling.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate_video_prior import (
    aggregate,
    metricize,
    numeric_key,
    solve_affine_normal_equations,
    spatial_metrics,
    temporal_metrics,
)


SCARED_DISP_SCALE = 128.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--prediction_dir", type=Path, required=True)
    parser.add_argument("--prediction_glob", default="frame_*.npy")
    parser.add_argument("--max_frames", type=int, default=40)
    parser.add_argument("--stratum_size", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def evaluate_range(
    predictions: list[np.ndarray],
    gt_depths: list[np.ndarray],
    gt_invdepths: list[np.ndarray],
    masks: list[np.ndarray],
    start: int,
    end: int,
) -> dict:
    pred = predictions[start:end]
    gt = gt_depths[start:end]
    gt_inv = gt_invdepths[start:end]
    valid = masks[start:end]
    scale, shift = solve_affine_normal_equations(pred, gt_inv, valid)
    clip_depths = [metricize(x, scale, shift)[1] for x in pred]
    rows = [
        spatial_metrics(depth, target, mask)
        for depth, target, mask in zip(clip_depths, gt, valid)
    ]
    metrics = aggregate(rows)
    metrics.update(temporal_metrics(clip_depths, gt, valid))
    return {
        "offset_range": [start, end],
        "scale": scale,
        "shift": shift,
        "metrics": metrics,
    }


def main() -> None:
    args = parse_args()
    data_dir = args.keyframe_dir / "data"
    disparity_paths = sorted((data_dir / "disparity").glob("*.png"))
    prediction_paths = sorted(
        args.prediction_dir.glob(args.prediction_glob), key=numeric_key
    )
    count = min(len(disparity_paths), len(prediction_paths), args.max_frames)
    if count == 0:
        raise RuntimeError("No paired predictions and SCARED ground truth found")

    calibration = json.loads((args.keyframe_dir / "stereo_calib.json").read_text())
    depth_to_disparity = -float(calibration["P2"]["data"][3])
    predictions = []
    gt_depths = []
    gt_invdepths = []
    masks = []
    for disparity_path, prediction_path in zip(
        disparity_paths[:count], prediction_paths[:count]
    ):
        raw_disparity = cv2.imread(str(disparity_path), cv2.IMREAD_UNCHANGED)
        disparity = raw_disparity.astype(np.float32) / SCARED_DISP_SCALE
        depth = depth_to_disparity / np.maximum(disparity, 1e-6)
        prediction = np.load(prediction_path).astype(np.float32).squeeze()
        if prediction.shape != depth.shape:
            prediction = cv2.resize(
                prediction,
                (depth.shape[1], depth.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        mask = (disparity > 0) & np.isfinite(prediction)
        predictions.append(prediction)
        gt_depths.append(depth)
        gt_invdepths.append(1.0 / np.maximum(depth, 1e-6))
        masks.append(mask)

    clip_scale, clip_shift = solve_affine_normal_equations(
        predictions, gt_invdepths, masks
    )
    clip_depths = [
        metricize(prediction, clip_scale, clip_shift)[1]
        for prediction in predictions
    ]
    clip_rows = [
        spatial_metrics(depth, gt, mask)
        for depth, gt, mask in zip(clip_depths, gt_depths, masks)
    ]
    clip_metrics = aggregate(clip_rows)
    clip_metrics.update(temporal_metrics(clip_depths, gt_depths, masks))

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
        depth = metricize(prediction, scale, shift)[1]
        frame_scales.append(scale)
        frame_shifts.append(shift)
        frame_depths.append(depth)
        frame_rows.append(spatial_metrics(depth, gt, mask))
    frame_metrics = aggregate(frame_rows)
    frame_metrics.update(temporal_metrics(frame_depths, gt_depths, masks))

    strata = [
        evaluate_range(
            predictions,
            gt_depths,
            gt_invdepths,
            masks,
            start,
            min(start + args.stratum_size, count),
        )
        for start in range(0, count, args.stratum_size)
    ]
    headline_end = min(args.stratum_size, count)
    headline_bins = [
        evaluate_range(
            predictions,
            gt_depths,
            gt_invdepths,
            masks,
            start,
            min(start + 5, headline_end),
        )
        for start in range(0, headline_end, 5)
    ]
    output = {
        "keyframe_dir": str(args.keyframe_dir),
        "dataset_id": args.keyframe_dir.parent.name,
        "keyframe_id": args.keyframe_dir.name,
        "prediction_dir": str(args.prediction_dir),
        "num_frames": count,
        "diagnostic_only": True,
        "gt_warning": "SCARED warped GT decays with keyframe offset; inspect strata.",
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
        "offset_strata": strata,
        "headline_offset_bins": headline_bins,
        "clip_per_frame": clip_rows,
        "frame_oracle_per_frame": frame_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
