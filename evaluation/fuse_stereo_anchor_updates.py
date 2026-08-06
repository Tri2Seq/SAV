"""Fuse PromptStereo and PPMStereo metric anchors from iterative convergence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--prompt_updates", type=Path, required=True)
    parser.add_argument("--ppm_updates", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    return parser.parse_args()


def matrix(calibration: dict, name: str) -> np.ndarray:
    item = calibration[name]
    return np.asarray(item["data"], dtype=np.float64).reshape(
        item["rows"], item["cols"]
    )


def load_updates(path: Path) -> np.ndarray:
    return np.stack(
        [np.load(item).astype(np.float64) for item in sorted(path.glob("*.npy"))]
    )


def main() -> None:
    args = parse_args()
    calibration = json.loads(
        (args.keyframe_dir / "stereo_calib.json").read_text()
    )
    depth_to_disparity = -matrix(calibration, "P2")[0, 3]
    prompt = load_updates(args.prompt_updates)
    ppm = load_updates(args.ppm_updates)

    prompt_depth = depth_to_disparity / np.maximum(prompt[-1], 1e-6)
    ppm_depth = depth_to_disparity / np.maximum(ppm[-1], 1e-6)
    prompt_update = np.median(np.abs(np.diff(prompt, axis=0)), axis=0)
    ppm_update = np.median(np.abs(np.diff(ppm, axis=0)), axis=0)
    prompt_weight = 1.0 / (
        1.0 + prompt_update / (np.median(prompt_update) + 1e-6)
    )
    ppm_weight = 1.0 / (
        1.0 + ppm_update / (np.median(ppm_update) + 1e-6)
    )
    agreement = (
        2.0
        * np.minimum(prompt_depth, ppm_depth)
        / np.maximum(prompt_depth + ppm_depth, 1e-6)
    )
    anchors = {
        "equal": 0.5 * (prompt_depth + ppm_depth),
        "weighted": (
            prompt_weight * prompt_depth + ppm_weight * ppm_depth
        )
        / (prompt_weight + ppm_weight),
    }
    for name, depth in anchors.items():
        output_dir = args.output_dir / name
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(
            output_dir / "disparity_00000.npy",
            (depth_to_disparity / np.maximum(depth, 1e-6)).astype(np.float32),
        )
        np.save(
            output_dir / "agreement_00000.npy",
            agreement.astype(np.float32),
        )


if __name__ == "__main__":
    main()
