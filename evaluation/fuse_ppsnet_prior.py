"""Fuse a relative PPSNet disparity prior into metric SAV predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sav_root", type=Path, required=True)
    parser.add_argument("--pps_root", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--max_delta", type=float, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def align_prior(prior: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    valid = (
        np.isfinite(prior)
        & np.isfinite(anchor)
        & (prior > 0)
        & (anchor > 0)
    )
    prior_values = prior[valid]
    anchor_values = anchor[valid]
    prior_q10, prior_q50, prior_q90 = np.quantile(
        prior_values, (0.1, 0.5, 0.9)
    )
    anchor_q10, anchor_q50, anchor_q90 = np.quantile(
        anchor_values, (0.1, 0.5, 0.9)
    )
    scale = (anchor_q90 - anchor_q10) / max(prior_q90 - prior_q10, 1e-6)
    return scale * (prior - prior_q50) + anchor_q50


def main() -> None:
    args = parse_args()
    for clip in args.clips:
        output = args.output_root / clip
        output.mkdir(parents=True, exist_ok=True)
        for index in range(args.max_frames):
            name = f"disparity_{index:05d}.npy"
            anchor = np.load(args.sav_root / clip / name).astype(np.float32).squeeze()
            prior = np.load(args.pps_root / clip / name).astype(np.float32).squeeze()
            aligned = align_prior(prior, anchor)
            residual = np.clip(
                aligned - anchor, -args.max_delta, args.max_delta
            )
            fused = anchor + args.alpha * residual
            np.save(output / name, fused.astype(np.float32))
        print(clip, flush=True)


if __name__ == "__main__":
    main()
