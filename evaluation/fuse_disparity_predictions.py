"""Fuse two metric-disparity prediction directories with a fixed weight."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary_dir", type=Path, required=True)
    parser.add_argument("--secondary_dir", type=Path, required=True)
    parser.add_argument("--secondary_weight", type=float, required=True)
    parser.add_argument(
        "--filter_target",
        choices=("residual", "secondary"),
        default="residual",
        help=(
            "Filter the secondary-minus-primary residual, or filter the "
            "secondary prediction directly as a generic smoothing control."
        ),
    )
    parser.add_argument(
        "--temporal_reduction",
        choices=(
            "none",
            "mean",
            "median",
            "prefix_mean",
            "leave_one_out_mean",
            "boxcar",
            "gaussian",
            "ema",
            "dft_lowpass",
        ),
        default="none",
    )
    parser.add_argument("--prefix_frames", type=int, default=5)
    parser.add_argument(
        "--spatial_reduction",
        choices=("none", "scalar", "row", "column"),
        default="none",
    )
    parser.add_argument("--filter_size", type=int, default=5)
    parser.add_argument("--gaussian_sigma", type=float, default=1.0)
    parser.add_argument("--ema_decay", type=float, default=0.8)
    parser.add_argument(
        "--dft_keep",
        type=int,
        default=1,
        help="Number of rFFT coefficients to retain, including DC.",
    )
    parser.add_argument("--max_frames", type=int, default=0)
    parser.add_argument("--output_dir", type=Path, required=True)
    return parser.parse_args()


def centered_filter(
    values: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    radius = len(weights) // 2
    padded = np.pad(values, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    return np.stack(
        [
            np.tensordot(
                weights,
                padded[index : index + len(weights)],
                axes=(0, 0),
            )
            for index in range(len(values))
        ]
    ).astype(np.float32)


def reduce_temporally(correction: np.ndarray, args) -> np.ndarray:
    if args.temporal_reduction == "mean":
        return np.mean(correction, axis=0, keepdims=True)
    if args.temporal_reduction == "median":
        return np.median(correction, axis=0, keepdims=True)
    if args.temporal_reduction == "prefix_mean":
        if not 1 <= args.prefix_frames <= len(correction):
            raise ValueError(
                "--prefix_frames must be within the prediction sequence"
            )
        return np.mean(
            correction[: args.prefix_frames], axis=0, keepdims=True
        )
    if args.temporal_reduction == "leave_one_out_mean":
        if len(correction) < 2:
            raise ValueError("Leave-one-out mean needs at least two frames")
        return (
            (np.sum(correction, axis=0, keepdims=True) - correction)
            / (len(correction) - 1)
        )
    if args.temporal_reduction in ("boxcar", "gaussian"):
        if args.filter_size < 1 or args.filter_size % 2 == 0:
            raise ValueError("--filter_size must be a positive odd integer")
        if args.temporal_reduction == "boxcar":
            weights = np.ones(args.filter_size, dtype=np.float32)
        else:
            if args.gaussian_sigma <= 0:
                raise ValueError("--gaussian_sigma must be positive")
            radius = args.filter_size // 2
            positions = np.arange(-radius, radius + 1, dtype=np.float32)
            weights = np.exp(
                -0.5 * (positions / args.gaussian_sigma) ** 2
            )
        weights /= weights.sum()
        return centered_filter(correction, weights)
    if args.temporal_reduction == "ema":
        if not 0.0 <= args.ema_decay < 1.0:
            raise ValueError("--ema_decay must be in [0, 1)")
        filtered = np.empty_like(correction)
        filtered[0] = correction[0]
        for index in range(1, len(correction)):
            filtered[index] = (
                args.ema_decay * filtered[index - 1]
                + (1.0 - args.ema_decay) * correction[index]
            )
        return filtered
    if args.temporal_reduction == "dft_lowpass":
        frequencies = np.fft.rfft(correction, axis=0)
        if not 1 <= args.dft_keep <= len(frequencies):
            raise ValueError(
                "--dft_keep must retain at least DC and no more than "
                f"{len(frequencies)} coefficients"
            )
        frequencies[args.dft_keep :] = 0
        return np.fft.irfft(
            frequencies, n=len(correction), axis=0
        ).astype(np.float32)
    return correction


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.secondary_weight <= 1.0:
        raise ValueError("--secondary_weight must be in [0, 1]")

    primary_paths = sorted(args.primary_dir.glob("disparity_*.npy"))
    secondary_paths = sorted(args.secondary_dir.glob("disparity_*.npy"))
    if args.max_frames > 0:
        primary_paths = primary_paths[: args.max_frames]
        secondary_paths = secondary_paths[: args.max_frames]
    if not primary_paths or [p.name for p in primary_paths] != [
        p.name for p in secondary_paths
    ]:
        raise RuntimeError("Prediction files are empty or do not match")

    primary = np.stack(
        [np.load(path).astype(np.float32) for path in primary_paths]
    )
    secondary = np.stack(
        [np.load(path).astype(np.float32) for path in secondary_paths]
    )
    if primary.shape != secondary.shape:
        raise RuntimeError(
            f"Shape mismatch: {primary.shape} versus {secondary.shape}"
        )

    if args.filter_target == "secondary":
        if args.spatial_reduction != "none":
            raise ValueError(
                "Spatial reduction is only defined for residual filtering"
            )
        prediction = reduce_temporally(secondary, args)
        if len(prediction) == 1 and len(secondary) > 1:
            prediction = np.broadcast_to(
                prediction, secondary.shape
            ).copy()
    else:
        correction = secondary - primary
        correction = reduce_temporally(correction, args)
        if args.spatial_reduction == "scalar":
            correction = np.mean(correction, axis=(-2, -1), keepdims=True)
        elif args.spatial_reduction == "row":
            correction = np.mean(correction, axis=-1, keepdims=True)
        elif args.spatial_reduction == "column":
            correction = np.mean(correction, axis=-2, keepdims=True)
        prediction = primary + args.secondary_weight * correction

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for primary_path, frame_prediction in zip(primary_paths, prediction):
        if frame_prediction.shape != primary[0].shape:
            raise RuntimeError(
                f"Shape mismatch for {primary_path.name}: "
                f"{frame_prediction.shape} versus {primary[0].shape}"
            )
        np.save(
            args.output_dir / primary_path.name,
            frame_prediction.astype(np.float32),
        )

    print(f"Wrote {len(primary_paths)} predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
