"""Attribute an adaptation residual to temporal frequency bands on SCARED."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


SCARED_DISPARITY_SCALE = 128.0


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--base_dir", type=Path, required=True)
    parser.add_argument("--adapted_dir", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--sample_pixels", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_prediction(path, target_shape):
    prediction = np.load(path).astype(np.float32).squeeze()
    if prediction.shape != target_shape:
        old_width = prediction.shape[1]
        prediction = cv2.resize(
            prediction,
            (target_shape[1], target_shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
        prediction *= target_shape[1] / old_width
    return prediction


def band_metrics(component, target, residual_energy, target_energy):
    component_energy = float(np.sum(component * component))
    dot = float(np.sum(component * target))
    cosine = dot / np.sqrt(max(component_energy * target_energy, 1e-24))
    error_after = float(np.sum((target - component) ** 2))
    oracle_alpha = dot / max(component_energy, 1e-24)
    oracle_error = float(
        np.sum((target - oracle_alpha * component) ** 2)
    )
    return {
        "residual_energy_fraction": component_energy
        / max(residual_energy, 1e-24),
        "cosine_to_required_correction": cosine,
        "error_reduction_fraction": 1.0 - error_after / target_energy,
        "oracle_alpha": oracle_alpha,
        "oracle_error_reduction_fraction": 1.0
        - oracle_error / target_energy,
    }


def main():
    args = parse_args()
    gt_paths = sorted(
        (args.keyframe_dir / "data" / "disparity").glob("*.png")
    )[: args.max_frames]
    base_paths = sorted(args.base_dir.glob("disparity_*.npy"))[
        : args.max_frames
    ]
    adapted_paths = sorted(args.adapted_dir.glob("disparity_*.npy"))[
        : args.max_frames
    ]
    if not gt_paths or not (
        len(gt_paths) == len(base_paths) == len(adapted_paths)
    ):
        raise RuntimeError("GT, base, and adapted frame counts must match")

    gt = np.stack(
        [
            cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32)
            / SCARED_DISPARITY_SCALE
            for path in gt_paths
        ]
    )
    base = np.stack(
        [load_prediction(path, gt.shape[1:]) for path in base_paths]
    )
    adapted = np.stack(
        [load_prediction(path, gt.shape[1:]) for path in adapted_paths]
    )
    valid_pixels = np.flatnonzero(
        np.all(
            (gt > 0)
            & np.isfinite(gt)
            & np.isfinite(base)
            & np.isfinite(adapted),
            axis=0,
        ).ravel()
    )
    if not len(valid_pixels):
        raise RuntimeError("No pixels are valid in every frame")
    if len(valid_pixels) > args.sample_pixels:
        rng = np.random.default_rng(args.seed)
        valid_pixels = rng.choice(
            valid_pixels, args.sample_pixels, replace=False
        )

    residual = (adapted - base).reshape(len(gt), -1)[:, valid_pixels]
    required = (gt - base).reshape(len(gt), -1)[:, valid_pixels]
    residual_spectrum = np.fft.rfft(residual, axis=0)
    required_spectrum = np.fft.rfft(required, axis=0)
    residual_energy = float(np.sum(residual * residual))
    target_energy = float(np.sum(required * required))

    bands = []
    cumulative = []
    for frequency in range(len(residual_spectrum)):
        isolated = np.zeros_like(residual_spectrum)
        isolated[frequency] = residual_spectrum[frequency]
        component = np.fft.irfft(
            isolated, n=len(residual), axis=0
        ).astype(np.float32)
        required_isolated = np.zeros_like(required_spectrum)
        required_isolated[frequency] = required_spectrum[frequency]
        required_band = np.fft.irfft(
            required_isolated, n=len(required), axis=0
        ).astype(np.float32)
        band_row = {
            "frequency_index": frequency,
            "cycles_per_clip": frequency,
            **band_metrics(
                component, required, residual_energy, target_energy
            ),
        }
        band_energy = float(np.sum(required_band * required_band))
        band_row["same_band_cosine"] = float(
            np.sum(component * required_band)
            / np.sqrt(
                max(float(np.sum(component * component)) * band_energy, 1e-24)
            )
        )
        bands.append(band_row)

        lowpass_spectrum = residual_spectrum.copy()
        lowpass_spectrum[frequency + 1 :] = 0
        lowpass = np.fft.irfft(
            lowpass_spectrum, n=len(residual), axis=0
        ).astype(np.float32)
        cumulative.append(
            {
                "retained_coefficients": frequency + 1,
                "max_cycles_per_clip": frequency,
                **band_metrics(
                    lowpass, required, residual_energy, target_energy
                ),
            }
        )

    output = {
        "keyframe_dir": str(args.keyframe_dir),
        "base_dir": str(args.base_dir),
        "adapted_dir": str(args.adapted_dir),
        "num_frames": len(gt),
        "sampled_pixels": len(valid_pixels),
        "mask": "pixels valid in every frame",
        "bands": bands,
        "cumulative_lowpass": cumulative,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
