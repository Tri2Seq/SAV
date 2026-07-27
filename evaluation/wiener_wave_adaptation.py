"""Fit and apply a train-estimated spectral contraction of adaptation residuals."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np


def numeric_key(path: Path) -> int:
    values = re.findall(r"\d+", path.stem)
    return int(values[-1]) if values else -1


def prediction_stack(path: Path) -> np.ndarray:
    paths = sorted(path.glob("disparity_*.npy"), key=numeric_key)
    if not paths:
        raise RuntimeError(f"No disparity predictions found in {path}")
    return np.stack(
        [np.load(item).astype(np.float32).squeeze() for item in paths]
    )


def resize_disparity(
    disparity: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    source_width = disparity.shape[-1]
    if disparity.shape[-2:] == (height, width):
        return disparity
    return np.stack(
        [
            cv2.resize(
                frame,
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            )
            for frame in disparity
        ]
    ) * (width / source_width)


def fit(args: argparse.Namespace) -> None:
    cache_paths = sorted(args.train_cache.glob("d*_k*.npz"))
    if not cache_paths:
        raise RuntimeError(f"No training caches found in {args.train_cache}")

    cross = None
    power = None
    support = np.zeros(0, dtype=np.int64)
    base_error = 0.0
    adapted_error = 0.0
    valid_count = 0
    clips = []
    for cache_path in cache_paths:
        clip = cache_path.stem
        cache = np.load(cache_path)
        target = cache["ground_truth"].astype(np.float32)
        valid = cache["valid"].astype(bool)
        base = resize_disparity(
            prediction_stack(args.train_base / clip),
            *target.shape[-2:],
        )
        adapted = resize_disparity(
            prediction_stack(args.train_adapted / clip),
            *target.shape[-2:],
        )
        if base.shape != target.shape or adapted.shape != target.shape:
            raise RuntimeError(f"Shape mismatch for {clip}")

        common = valid.all(axis=0)
        residual = adapted - base
        required = target - base
        residual_spectrum = np.fft.rfft(residual, axis=0)
        required_spectrum = np.fft.rfft(required, axis=0)
        clip_cross = (
            residual_spectrum.conj() * required_spectrum
        )[:, common].sum(axis=1)
        clip_power = np.square(
            np.abs(residual_spectrum)
        )[:, common].sum(axis=1)
        if cross is None:
            cross = np.zeros_like(clip_cross)
            power = np.zeros_like(clip_power)
            support = np.zeros_like(clip_power, dtype=np.int64)
        cross += clip_cross
        power += clip_power
        support += int(common.sum())
        base_error += np.abs(base - target)[valid].sum()
        adapted_error += np.abs(adapted - target)[valid].sum()
        valid_count += int(valid.sum())
        clips.append(
            {
                "clip": clip,
                "all_frame_pixels": int(common.sum()),
                "valid_samples": int(valid.sum()),
            }
        )

    unconstrained = np.real(cross) / np.maximum(power, 1e-12)
    contraction = np.clip(unconstrained, 0.0, 1.0)
    report = {
        "estimator": (
            "per-frequency real least-squares projection constrained to [0,1]"
        ),
        "train_base": str(args.train_base),
        "train_adapted": str(args.train_adapted),
        "train_cache": str(args.train_cache),
        "num_clips": len(clips),
        "frames": int(2 * (len(contraction) - 1)),
        "train_base_epe": float(base_error / valid_count),
        "train_adapted_epe": float(adapted_error / valid_count),
        "frequencies": [
            {
                "index": index,
                "unconstrained": float(unconstrained[index]),
                "contraction": float(contraction[index]),
                "cross_real": float(np.real(cross[index])),
                "residual_power": float(power[index]),
                "all_frame_pixels": int(support[index]),
            }
            for index in range(len(contraction))
        ],
        "clips": clips,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key not in ("frequencies", "clips")
            },
            indent=2,
        )
    )
    print("contraction", contraction.tolist())


def apply(args: argparse.Namespace) -> None:
    report = json.loads(args.report.read_text())
    contraction = np.asarray(
        [row["contraction"] for row in report["frequencies"]],
        dtype=np.float64,
    )
    base = prediction_stack(args.base)
    adapted = prediction_stack(args.adapted)
    if base.shape != adapted.shape:
        raise RuntimeError(
            f"Prediction shape mismatch: {base.shape} versus {adapted.shape}"
        )
    expected = base.shape[0] // 2 + 1
    if len(contraction) != expected:
        raise RuntimeError(
            f"Filter has {len(contraction)} coefficients, expected {expected}"
        )
    residual_spectrum = np.fft.rfft(adapted - base, axis=0)
    filtered = np.fft.irfft(
        residual_spectrum * contraction[:, None, None],
        n=base.shape[0],
        axis=0,
    )
    output = base + filtered
    args.output.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(output):
        np.save(
            args.output / f"disparity_{index:05d}.npy",
            frame.astype(np.float32),
        )
    print(
        json.dumps(
            {
                "base": str(args.base),
                "adapted": str(args.adapted),
                "output": str(args.output),
                "frames": len(output),
            },
            indent=2,
        )
    )


def posterior(args: argparse.Namespace) -> None:
    if len(args.adapted) < 3:
        raise ValueError("At least three adapted predictions are required")
    base = prediction_stack(args.base)
    adapted = [prediction_stack(path) for path in args.adapted]
    if any(item.shape != base.shape for item in adapted):
        raise RuntimeError("All prediction stacks must have the same shape")

    residual_spectra = np.stack(
        [np.fft.rfft(item - base, axis=0) for item in adapted]
    )
    mean = residual_spectra.mean(axis=0)
    sample_variance = np.square(
        np.abs(residual_spectra - mean[None])
    ).sum(axis=0) / (len(adapted) - 1)
    mean_noise = sample_variance / len(adapted)
    if args.shrinkage == "global":
        mean_power = np.square(np.abs(mean)).mean(axis=(1, 2))
        noise_power = mean_noise.mean(axis=(1, 2))
        signal_power = np.maximum(mean_power - noise_power, 0)
        shrinkage = signal_power / np.maximum(
            signal_power + noise_power,
            1e-20,
        )
        filtered_spectrum = mean * shrinkage[:, None, None]
    else:
        signal_power = np.maximum(
            np.square(np.abs(mean)) - mean_noise,
            0,
        )
        shrinkage = signal_power / np.maximum(
            signal_power + mean_noise,
            1e-20,
        )
        filtered_spectrum = mean * shrinkage
    correction = np.fft.irfft(
        filtered_spectrum,
        n=base.shape[0],
        axis=0,
    )
    output = base + correction
    args.output.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(output):
        np.save(
            args.output / f"disparity_{index:05d}.npy",
            frame.astype(np.float32),
        )
    summary = {
        "estimator": (
            "positive-part empirical-Bayes posterior mean in temporal "
            "Fourier function space"
        ),
        "shrinkage": args.shrinkage,
        "base": str(args.base),
        "adapted": [str(path) for path in args.adapted],
        "output": str(args.output),
        "frames": len(output),
        "mean_shrinkage": float(shrinkage.mean()),
        "zero_fraction": float(np.mean(shrinkage == 0)),
        "per_frequency_mean_shrinkage": [
            float(value)
            for value in (
                shrinkage
                if shrinkage.ndim == 1
                else shrinkage.mean(axis=(1, 2))
            )
        ],
    }
    if args.posterior_report is not None:
        args.posterior_report.parent.mkdir(parents=True, exist_ok=True)
        args.posterior_report.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    fit_parser = subparsers.add_parser("fit")
    fit_parser.add_argument("--train_base", type=Path, required=True)
    fit_parser.add_argument("--train_adapted", type=Path, required=True)
    fit_parser.add_argument("--train_cache", type=Path, required=True)
    fit_parser.add_argument("--report", type=Path, required=True)
    fit_parser.set_defaults(function=fit)

    apply_parser = subparsers.add_parser("apply")
    apply_parser.add_argument("--report", type=Path, required=True)
    apply_parser.add_argument("--base", type=Path, required=True)
    apply_parser.add_argument("--adapted", type=Path, required=True)
    apply_parser.add_argument("--output", type=Path, required=True)
    apply_parser.set_defaults(function=apply)

    posterior_parser = subparsers.add_parser("posterior")
    posterior_parser.add_argument("--base", type=Path, required=True)
    posterior_parser.add_argument(
        "--adapted",
        type=Path,
        nargs="+",
        required=True,
    )
    posterior_parser.add_argument(
        "--shrinkage",
        choices=("global", "local"),
        required=True,
    )
    posterior_parser.add_argument("--output", type=Path, required=True)
    posterior_parser.add_argument("--posterior_report", type=Path)
    posterior_parser.set_defaults(function=posterior)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
