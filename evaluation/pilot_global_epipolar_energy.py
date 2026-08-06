"""Correct video-stereo scale drift with a pure-RGB global epipolar energy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from probe_dichromatic_candidate_likelihood import (
    affine_residual,
    chromaticity,
    estimate_illuminant,
    gain_residual,
    project_illuminant,
    read_rgb,
    zncc_cost,
)


METHODS = ("zncc", "local_gain", "affine", "dichromatic")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--prediction_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--start_frame", type=int, default=0)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--radius", type=int, default=16)
    parser.add_argument("--mode", choices=("offset", "scale"), default="offset")
    parser.add_argument("--scale_radius", type=float, default=0.15)
    parser.add_argument("--scale_step", type=float, default=0.01)
    parser.add_argument("--patch_size", type=int, default=9)
    return parser.parse_args()


def scale_costs(
    left: np.ndarray,
    right: np.ndarray,
    disparity: np.ndarray,
    scales: np.ndarray,
    patch_size: int,
) -> dict[str, np.ndarray]:
    height, width = disparity.shape
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    illuminant = estimate_illuminant(left, right)
    left_projected = project_illuminant(left, illuminant)
    left_chromaticity = chromaticity(left)
    costs = {method: [] for method in METHODS}
    for scale in scales:
        warped = cv2.remap(
            right,
            grid_x - scale * disparity,
            grid_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        costs["zncc"].append(zncc_cost(left, warped, patch_size))
        costs["local_gain"].append(gain_residual(left, warped, patch_size))
        costs["affine"].append(affine_residual(left, warped, patch_size))
        projected = gain_residual(
            left_projected, project_illuminant(warped, illuminant), patch_size
        )
        chroma = np.mean(
            (left_chromaticity - chromaticity(warped)) ** 2, axis=-1
        )
        chroma = cv2.boxFilter(
            chroma, -1, (patch_size, patch_size), normalize=True,
            borderType=cv2.BORDER_REFLECT,
        )
        costs["dichromatic"].append(projected + 0.1 * chroma)
    return {method: np.stack(values, axis=-1) for method, values in costs.items()}


def main() -> None:
    args = parse_args()
    data = args.keyframe_dir / "data"
    frame_slice = slice(args.start_frame, args.start_frame + args.max_frames)
    left_paths = sorted((data / "left_rectified").glob("*.png"))[frame_slice]
    right_paths = sorted((data / "right_rectified").glob("*.png"))[frame_slice]
    prediction_paths = sorted(args.prediction_dir.glob("disparity_*.npy"))[frame_slice]
    values = (
        np.arange(-args.radius, args.radius + 1, dtype=np.float32)
        if args.mode == "offset"
        else np.arange(
            1.0 - args.scale_radius,
            1.0 + args.scale_radius + args.scale_step / 2,
            args.scale_step,
            dtype=np.float32,
        )
    )
    selected = {method: [] for method in METHODS}
    energies = {method: [] for method in METHODS}
    for method in METHODS:
        (args.output_dir / method).mkdir(parents=True, exist_ok=True)

    for local_frame, (left_path, right_path, prediction_path) in enumerate(
        zip(left_paths, right_paths, prediction_paths)
    ):
        frame = args.start_frame + local_frame
        left = read_rgb(left_path, args.width)
        right = read_rgb(right_path, args.width)
        prediction = np.load(prediction_path).astype(np.float32).squeeze()
        disparity = cv2.resize(
            prediction, (left.shape[1], left.shape[0]), interpolation=cv2.INTER_LINEAR
        ) * (left.shape[1] / prediction.shape[1])
        if args.mode == "offset":
            from probe_dichromatic_candidate_likelihood import candidate_costs
            volumes, _ = candidate_costs(
                left, right, disparity, values.tolist(), args.patch_size
            )
        else:
            volumes = scale_costs(left, right, disparity, values, args.patch_size)
        gray = left.mean(axis=-1)
        gradient = np.hypot(
            cv2.Sobel(gray, cv2.CV_32F, 1, 0),
            cv2.Sobel(gray, cv2.CV_32F, 0, 1),
        )
        yy, xx = np.mgrid[: disparity.shape[0], : disparity.shape[1]]
        minimum_x = (
            xx - disparity - values.max()
            if args.mode == "offset" else xx - disparity * values.max()
        )
        maximum_x = (
            xx - disparity - values.min()
            if args.mode == "offset" else xx - disparity * values.min()
        )
        support = (
            (minimum_x >= args.patch_size // 2)
            & (maximum_x < disparity.shape[1] - args.patch_size // 2)
            & (gradient >= np.quantile(gradient, 0.5))
            & (left.max(axis=-1) < 0.98)
        )
        for method in METHODS:
            energy = np.median(volumes[method][support], axis=0)
            index = int(np.argmin(energy))
            value = float(values[index])
            corrected = (
                prediction + value * prediction.shape[1] / args.width
                if args.mode == "offset" else prediction * value
            )
            np.save(
                args.output_dir / method / f"disparity_{frame:05d}.npy",
                corrected.astype(np.float32),
            )
            selected[method].append(value)
            energies[method].append(energy.tolist())
        print(
            f"{frame:04d} "
            + " ".join(f"{method}={selected[method][-1]:.3f}" for method in METHODS),
            flush=True,
        )

    payload = {
        "input_contract": "rectified stereo RGB video and PPMS disparity only",
        "mode": args.mode,
        "candidate_values": values.tolist(),
        "search_width": args.width,
        "selected_offsets": selected,
        "energies": energies,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
