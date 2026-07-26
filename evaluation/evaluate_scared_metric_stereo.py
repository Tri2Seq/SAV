"""Evaluate metric stereo disparities on trustworthy early SCARED offsets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from evaluate_video_prior import (
    aggregate,
    numeric_key,
    spatial_metrics,
    temporal_metrics,
)


SCARED_DISPARITY_SCALE = 128.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--prediction_dir", type=Path, required=True)
    parser.add_argument("--prediction_glob", default="disparity_*.npy")
    parser.add_argument("--prediction_scale", type=float, default=1.0)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def disparity_metrics(prediction, target, mask) -> dict[str, float]:
    error = np.abs(prediction[mask] - target[mask])
    return {
        "epe_px": float(error.mean()),
        "bad1_pct": float((error > 1.0).mean() * 100.0),
        "bad2_pct": float((error > 2.0).mean() * 100.0),
    }


def summarize_range(disparity_rows, depth_rows, depths, gt_depths, masks):
    disparity_summary = {
        key: float(np.mean([row[key] for row in disparity_rows]))
        for key in ("epe_px", "bad1_pct", "bad2_pct")
    }
    depth_summary = aggregate(depth_rows)
    depth_summary.update(temporal_metrics(depths, gt_depths, masks))
    return {"disparity": disparity_summary, "depth": depth_summary}


def main() -> None:
    args = parse_args()
    data_dir = args.keyframe_dir / "data"
    gt_paths = sorted((data_dir / "disparity").glob("*.png"), key=numeric_key)
    prediction_paths = sorted(
        args.prediction_dir.glob(args.prediction_glob), key=numeric_key
    )
    count = min(len(gt_paths), len(prediction_paths), args.max_frames)
    if count == 0:
        raise RuntimeError("No paired predictions and SCARED disparities found")

    calibration = json.loads((args.keyframe_dir / "stereo_calib.json").read_text())
    depth_to_disparity = -float(calibration["P2"]["data"][3])
    disparity_rows = []
    depth_rows = []
    depths = []
    gt_depths = []
    masks = []
    for gt_path, prediction_path in zip(gt_paths[:count], prediction_paths[:count]):
        gt_disparity = (
            cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
            / SCARED_DISPARITY_SCALE
        )
        if prediction_path.suffix == ".npy":
            prediction = np.load(prediction_path).astype(np.float32).squeeze()
        else:
            prediction = np.asarray(Image.open(prediction_path)).astype(np.float32)
        prediction /= args.prediction_scale
        if prediction.shape != gt_disparity.shape:
            old_width = prediction.shape[1]
            prediction = cv2.resize(
                prediction,
                (gt_disparity.shape[1], gt_disparity.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
            prediction *= gt_disparity.shape[1] / old_width
        mask = (
            (gt_disparity > 0)
            & np.isfinite(prediction)
            & (prediction > 0)
        )
        gt_depth = depth_to_disparity / np.maximum(gt_disparity, 1e-6)
        depth = depth_to_disparity / np.maximum(prediction, 1e-6)
        disparity_rows.append(disparity_metrics(prediction, gt_disparity, mask))
        depth_rows.append(spatial_metrics(depth, gt_depth, mask))
        depths.append(depth)
        gt_depths.append(gt_depth)
        masks.append(mask)

    headline = summarize_range(
        disparity_rows, depth_rows, depths, gt_depths, masks
    )
    bins = []
    for start in range(0, count, 5):
        end = min(start + 5, count)
        bins.append(
            {
                "offset_range": [start, end],
                **summarize_range(
                    disparity_rows[start:end],
                    depth_rows[start:end],
                    depths[start:end],
                    gt_depths[start:end],
                    masks[start:end],
                ),
            }
        )
    output = {
        "keyframe_dir": str(args.keyframe_dir),
        "dataset_id": args.keyframe_dir.parent.name,
        "keyframe_id": args.keyframe_dir.name,
        "prediction_dir": str(args.prediction_dir),
        "num_frames": count,
        "gt_warning": "Headline is restricted to early SCARED offsets.",
        "headline": headline,
        "offset_bins": bins,
        "per_frame_disparity": disparity_rows,
        "per_frame_depth": depth_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
