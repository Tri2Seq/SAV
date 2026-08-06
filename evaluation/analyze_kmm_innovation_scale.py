"""Measure KMM sensitivity to its single geometry innovation coefficient."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


SCALES = tuple(np.linspace(0.0, 1.25, 26))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--raw_root", type=Path, required=True)
    parser.add_argument("--kmm_root", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--source_scale", type=float, default=0.75)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def metric(
    prediction: np.ndarray,
    target: np.ndarray,
    depth_to_disparity: float,
) -> dict[str, float]:
    valid = (target > 0) & np.isfinite(prediction) & (prediction > 0)
    error = np.abs(prediction[valid] - target[valid])
    return {
        "epe_px": float(error.mean()),
        "bad2_pct": float((error > 2.0).mean() * 100.0),
        "mae_mm": float(
            np.abs(
                depth_to_disparity / prediction[valid]
                - depth_to_disparity / target[valid]
            ).mean()
        ),
    }


def mean(rows: list[dict[str, float]]) -> dict[str, float]:
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in rows[0]
    }


def main() -> None:
    args = parse_args()
    per_scale = {float(scale): {} for scale in SCALES}
    for clip in args.clips:
        calibration = json.loads(
            (args.data_root / clip / "stereo_calib.json").read_text()
        )
        depth_to_disparity = -float(calibration["P2"]["data"][3])
        targets = sorted(
            (args.data_root / clip / "data/disparity").glob("*.png")
        )[: args.max_frames]
        frame_rows = {float(scale): [] for scale in SCALES}
        for index, target_path in enumerate(targets):
            target = (
                cv2.imread(str(target_path), cv2.IMREAD_UNCHANGED)
                .astype(np.float32)
                / 128.0
            )
            raw = np.load(
                args.raw_root / clip / f"disparity_{index:05d}.npy"
            ).astype(np.float32).squeeze()
            source = np.load(
                args.kmm_root / clip / f"disparity_{index:05d}.npy"
            ).astype(np.float32).squeeze()
            projected = raw + (source - raw) / args.source_scale
            for scale in SCALES:
                prediction = raw + float(scale) * (projected - raw)
                frame_rows[float(scale)].append(
                    metric(prediction, target, depth_to_disparity)
                )
        for scale in SCALES:
            per_scale[float(scale)][clip] = mean(
                frame_rows[float(scale)]
            )

    overall = {
        str(scale): mean(list(per_clip.values()))
        for scale, per_clip in per_scale.items()
    }
    selected = {
        metric_name: min(
            overall,
            key=lambda scale: overall[scale][metric_name],
        )
        for metric_name in ("epe_px", "bad2_pct", "mae_mm")
    }
    output = {
        "protocol": {
            "clips": args.clips,
            "scales": list(SCALES),
            "source_scale": args.source_scale,
        },
        "selected_scale": selected,
        "overall": overall,
        "per_scale_per_clip": {
            str(scale): rows for scale, rows in per_scale.items()
        },
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"selected_scale": selected, "overall": overall}, indent=2))


if __name__ == "__main__":
    main()
