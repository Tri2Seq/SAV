"""Use KMM as a sparse metric calibrator for Metric Anything disocclusions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_root", type=Path, required=True)
    parser.add_argument("--kmm_root", type=Path, required=True)
    parser.add_argument("--metric_root", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for clip in args.clips:
        scaled_dir = args.output_root / "scaled" / clip
        fusion_dir = args.output_root / "fusion" / clip
        scaled_dir.mkdir(parents=True, exist_ok=True)
        fusion_dir.mkdir(parents=True, exist_ok=True)
        scales = []
        coverages = []
        for index in range(args.max_frames):
            filename = f"disparity_{index:05d}.npy"
            raw = np.load(args.raw_root / clip / filename).astype(
                np.float32
            ).squeeze()
            kmm = np.load(args.kmm_root / clip / filename).astype(
                np.float32
            ).squeeze()
            metric = np.load(args.metric_root / clip / filename).astype(
                np.float32
            ).squeeze()

            covered = kmm != raw
            valid = (
                covered
                & np.isfinite(kmm)
                & np.isfinite(metric)
                & (kmm > 0)
                & (metric > 0)
            )
            scale = float(np.median(kmm[valid] / metric[valid]))
            scaled = scale * metric
            output = kmm.copy()
            output[~covered] = scaled[~covered]
            np.save(scaled_dir / filename, scaled.astype(np.float32))
            np.save(fusion_dir / filename, output.astype(np.float32))
            scales.append(scale)
            coverages.append(float(covered.mean()))

        (fusion_dir / "calibration.json").write_text(
            json.dumps(
                {
                    "median_disparity_scales": scales,
                    "kmm_coverage": coverages,
                },
                indent=2,
            )
            + "\n"
        )
        print(
            f"{clip}: scale={np.mean(scales):.3f}, "
            f"coverage={100 * np.mean(coverages):.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
