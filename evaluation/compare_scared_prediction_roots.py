"""Compare multiple SCARED disparity prediction roots on one local cohort."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--prediction", action="append", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def metric_row(
    prediction: np.ndarray,
    target: np.ndarray,
    depth_to_disparity: float,
) -> dict[str, float]:
    valid = (
        (target > 0)
        & np.isfinite(prediction)
        & (prediction > 0)
    )
    error = np.abs(prediction[valid] - target[valid])
    target_depth = depth_to_disparity / target[valid]
    prediction_depth = depth_to_disparity / prediction[valid]
    return {
        "epe_px": float(error.mean()),
        "bad2_pct": float((error > 2.0).mean() * 100.0),
        "mae_mm": float(np.abs(prediction_depth - target_depth).mean()),
    }


def mean_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in rows[0]
    }


def main() -> None:
    args = parse_args()
    roots = {}
    for item in args.prediction:
        name, path = item.split("=", 1)
        roots[name] = Path(path)
    if args.reference not in roots:
        raise ValueError(f"Reference {args.reference!r} is not a prediction")

    per_method = {name: {} for name in roots}
    for clip in args.clips:
        calibration = json.loads(
            (args.data_root / clip / "stereo_calib.json").read_text()
        )
        depth_to_disparity = -float(calibration["P2"]["data"][3])
        target_paths = sorted(
            (args.data_root / clip / "data/disparity").glob("*.png")
        )[: args.max_frames]
        for name, root in roots.items():
            rows = []
            for index, target_path in enumerate(target_paths):
                target = (
                    cv2.imread(
                        str(target_path), cv2.IMREAD_UNCHANGED
                    ).astype(np.float32)
                    / 128.0
                )
                prediction = np.load(
                    root / clip / f"disparity_{index:05d}.npy"
                ).astype(np.float32).squeeze()
                rows.append(
                    metric_row(prediction, target, depth_to_disparity)
                )
            per_method[name][clip] = mean_rows(rows)

    overall = {
        name: mean_rows(list(per_clip.values()))
        for name, per_clip in per_method.items()
    }
    reference = overall[args.reference]
    improvements = {
        name: {
            key: 100.0 * (reference[key] - row[key]) / reference[key]
            for key in row
        }
        for name, row in overall.items()
        if name != args.reference
    }
    wins = {
        name: {
            key: sum(
                per_method[name][clip][key]
                < per_method[args.reference][clip][key]
                for clip in args.clips
            )
            for key in overall[name]
        }
        for name in roots
        if name != args.reference
    }
    output = {
        "protocol": {
            "aggregation": "frame mean, then equal-clip macro mean",
            "clips": args.clips,
            "frames_per_clip": args.max_frames,
            "reference": args.reference,
        },
        "overall": overall,
        "relative_improvement_percent": improvements,
        "clip_win_count": wins,
        "per_method_per_clip": per_method,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
