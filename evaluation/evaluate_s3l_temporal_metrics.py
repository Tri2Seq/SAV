#!/usr/bin/env python3
"""Compute the TCC/TMC metrics used by S3L on saved clip predictions."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity
from skimage.registration import optical_flow_tvl1

from datasets.scared_s3l import S3LClip, load_manifest


def _resize(value: np.ndarray, height: int) -> np.ndarray:
    if height <= 0 or value.shape[0] == height:
        return value.astype(np.float32)
    width = round(value.shape[1] * height / value.shape[0])
    return cv2.resize(value.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)


def _fill_invalid(value: np.ndarray) -> np.ndarray:
    valid = np.isfinite(value) & (value > 0)
    if not valid.any():
        raise ValueError("Depth frame has no valid pixels")
    filled = value.copy()
    filled[~valid] = np.median(value[valid])
    return filled


def _pair_data_range(first: np.ndarray, second: np.ndarray) -> float:
    return max(float(np.max((first, second)) - np.min((first, second))), 1e-6)


def _flow(depth_first: np.ndarray, depth_second: np.ndarray) -> np.ndarray:
    vertical, horizontal = optical_flow_tvl1(depth_first, depth_second)
    return np.stack((horizontal, vertical), axis=-1)


def evaluate_clip(args: tuple[S3LClip, Path, int]) -> dict[str, float | int | str]:
    clip, prediction_root, height = args
    clip_id = f"d{clip.dataset}k{clip.keyframe}"
    prediction_dir = prediction_root / clip_id
    depth_dir = clip.clip_root / "data" / "depthmap_rectified"
    tcc_values, tmc_values = [], []
    previous_prediction = previous_target = None
    for frame_id in range(clip.frame_count):
        prediction = np.load(prediction_dir / f"{frame_id:06d}.npy").astype(np.float32)
        target = cv2.imread(str(depth_dir / f"{frame_id:06d}.png"), cv2.IMREAD_UNCHANGED)
        if target is None:
            raise FileNotFoundError(depth_dir / f"{frame_id:06d}.png")
        prediction = _resize(_fill_invalid(prediction), height)
        target = _resize(_fill_invalid(target.astype(np.float32)), height)
        if previous_prediction is not None:
            prediction_change = np.abs(prediction - previous_prediction)
            target_change = np.abs(target - previous_target)
            tcc_values.append(structural_similarity(
                prediction_change, target_change,
                data_range=_pair_data_range(prediction_change, target_change),
            ))
            prediction_flow = _flow(previous_prediction, prediction)
            target_flow = _flow(previous_target, target)
            tmc_values.append(structural_similarity(
                prediction_flow, target_flow, channel_axis=-1,
                data_range=_pair_data_range(prediction_flow, target_flow),
            ))
        previous_prediction, previous_target = prediction, target
    return {
        "clip": clip_id,
        "frames": clip.frame_count,
        "pairs": len(tcc_values),
        "tcc": float(np.mean(tcc_values)),
        "tmc": float(np.mean(tmc_values)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("splits/s3l_scared_local.json"))
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--height", type=int, default=512, help="Evaluation height; 512 matches S3L input resolution")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    clips = load_manifest(args.manifest, "test")
    jobs = [(clip, args.prediction_dir, args.height) for clip in clips]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        rows = list(executor.map(evaluate_clip, jobs))
    result = {
        "protocol": {
            "metric": "ST-CLSTM TCC/TMC",
            "flow": "TV-L1 via skimage.registration.optical_flow_tvl1",
            "height": args.height,
            "aggregation": "adjacent-pair mean within clip, then equal-clip macro",
        },
        "macro_equal_clip": {
            "tcc": float(np.mean([row["tcc"] for row in rows])),
            "tmc": float(np.mean([row["tmc"] for row in rows])),
        },
        "per_clip": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["macro_equal_clip"], indent=2))


if __name__ == "__main__":
    main()
