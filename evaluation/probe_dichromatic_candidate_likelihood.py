"""Test a fixed dichromatic likelihood for endoscopic disparity candidates.

The dichromatic model writes an RGB observation as diffuse radiance plus an
additive specular component in the illuminant-colour direction. Projecting RGB
orthogonally to that direction removes the additive component. This probe asks
whether a patchwise gain fit in the projected space ranks the GT disparity
better than raw RGB, local gain, affine brightness, and chromaticity controls.
No model is trained and GT is used only to form and label candidate offsets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


DISPARITY_SCALE = 128.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/"
            "scared_processed"
        ),
    )
    parser.add_argument(
        "--clips",
        nargs="+",
        default=("3:3", "4:3", "5:1"),
    )
    parser.add_argument("--frames_per_clip", type=int, default=5)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--patch_size", type=int, default=9)
    parser.add_argument("--points_per_frame", type=int, default=20_000)
    parser.add_argument(
        "--offsets",
        type=float,
        nargs="+",
        default=(-4, -2, -1, 0, 1, 2, 4),
    )
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def read_rgb(path: Path, width: int) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Could not read {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height = round(image.shape[0] * width / image.shape[1])
    return cv2.resize(image, (width, height)).astype(np.float32) / 255.0


def read_disparity(path: Path, shape: tuple[int, int]) -> np.ndarray:
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise IOError(f"Could not read {path}")
    disparity = raw.astype(np.float32) / DISPARITY_SCALE
    old_width = disparity.shape[1]
    disparity = cv2.resize(
        disparity, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR
    )
    return disparity * shape[1] / old_width


def box_sum(value: np.ndarray, patch_size: int) -> np.ndarray:
    return cv2.boxFilter(
        value,
        ddepth=-1,
        ksize=(patch_size, patch_size),
        normalize=False,
        borderType=cv2.BORDER_REFLECT,
    )


def estimate_illuminant(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    pixels = np.concatenate((left.reshape(-1, 3), right.reshape(-1, 3)))
    intensity = pixels.mean(axis=1)
    threshold = np.quantile(intensity, 0.99)
    bright = pixels[intensity >= threshold]
    chromaticity = bright / np.maximum(
        np.linalg.norm(bright, axis=1, keepdims=True), 1e-6
    )
    illuminant = np.median(chromaticity, axis=0)
    return illuminant / max(np.linalg.norm(illuminant), 1e-6)


def project_illuminant(image: np.ndarray, illuminant: np.ndarray) -> np.ndarray:
    coefficient = np.einsum("hwc,c->hw", image, illuminant)
    return image - coefficient[..., None] * illuminant


def gain_residual(
    left: np.ndarray, right: np.ndarray, patch_size: int
) -> np.ndarray:
    cross = box_sum(np.sum(left * right, axis=-1), patch_size)
    left_energy = box_sum(np.sum(left * left, axis=-1), patch_size)
    right_energy = box_sum(np.sum(right * right, axis=-1), patch_size)
    gain = cross / np.maximum(left_energy, 1e-6)
    error = (
        right_energy - 2 * gain * cross + gain * gain * left_energy
    )
    return error / np.maximum(right_energy, 1e-6)


def affine_residual(
    left: np.ndarray, right: np.ndarray, patch_size: int
) -> np.ndarray:
    area = float(patch_size * patch_size * 3)
    left_sum = box_sum(left.sum(axis=-1), patch_size)
    right_sum = box_sum(right.sum(axis=-1), patch_size)
    left_energy = box_sum(np.sum(left * left, axis=-1), patch_size)
    right_energy = box_sum(np.sum(right * right, axis=-1), patch_size)
    cross = box_sum(np.sum(left * right, axis=-1), patch_size)
    denominator = area * left_energy - left_sum * left_sum
    gain = (
        area * cross - left_sum * right_sum
    ) / np.maximum(denominator, 1e-6)
    bias = (right_sum - gain * left_sum) / area
    error = (
        right_energy
        - 2 * gain * cross
        - 2 * bias * right_sum
        + gain * gain * left_energy
        + 2 * gain * bias * left_sum
        + area * bias * bias
    )
    return error / np.maximum(right_energy, 1e-6)


def zncc_cost(
    left: np.ndarray, right: np.ndarray, patch_size: int
) -> np.ndarray:
    left_gray = left.mean(axis=-1)
    right_gray = right.mean(axis=-1)
    area = float(patch_size * patch_size)
    left_sum = box_sum(left_gray, patch_size)
    right_sum = box_sum(right_gray, patch_size)
    cross = box_sum(left_gray * right_gray, patch_size)
    left_energy = box_sum(left_gray * left_gray, patch_size)
    right_energy = box_sum(right_gray * right_gray, patch_size)
    covariance = cross - left_sum * right_sum / area
    left_variance = left_energy - left_sum * left_sum / area
    right_variance = right_energy - right_sum * right_sum / area
    correlation = covariance / np.sqrt(
        np.maximum(left_variance * right_variance, 1e-8)
    )
    return 1.0 - np.clip(correlation, -1.0, 1.0)


def chromaticity(image: np.ndarray) -> np.ndarray:
    log_rgb = np.log(np.clip(image, 1e-4, 1.0))
    return log_rgb - log_rgb.mean(axis=-1, keepdims=True)


def candidate_costs(
    left: np.ndarray,
    right: np.ndarray,
    disparity: np.ndarray,
    offsets: list[float],
    patch_size: int,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    height, width = disparity.shape
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    illuminant = estimate_illuminant(left, right)
    left_projected = project_illuminant(left, illuminant)
    left_chromaticity = chromaticity(left)
    costs = {
        name: []
        for name in ("raw_rgb", "zncc", "local_gain", "affine", "dichromatic")
    }
    correct_discrepancy = None
    for offset in offsets:
        map_x = grid_x - disparity - offset
        warped = cv2.remap(
            right,
            map_x,
            grid_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        difference = np.mean(np.abs(left - warped), axis=-1)
        raw = box_sum(difference, patch_size) / (patch_size * patch_size)
        if offset == 0:
            local_intensity = box_sum(
                left.mean(axis=-1), patch_size
            ) / (patch_size * patch_size)
            correct_discrepancy = raw / np.maximum(local_intensity, 1e-3)
        costs["raw_rgb"].append(raw)
        costs["zncc"].append(zncc_cost(left, warped, patch_size))
        costs["local_gain"].append(gain_residual(left, warped, patch_size))
        costs["affine"].append(affine_residual(left, warped, patch_size))
        warped_projected = project_illuminant(warped, illuminant)
        projected_cost = gain_residual(
            left_projected, warped_projected, patch_size
        )
        chroma_cost = box_sum(
            np.mean(
                (left_chromaticity - chromaticity(warped)) ** 2, axis=-1
            ),
            patch_size,
        ) / (patch_size * patch_size)
        costs["dichromatic"].append(projected_cost + 0.1 * chroma_cost)
    return {
        name: np.stack(values, axis=-1) for name, values in costs.items()
    }, correct_discrepancy


def update_counts(
    totals: dict,
    costs: dict[str, np.ndarray],
    selected: np.ndarray,
    correct_index: int,
    stratum: str,
) -> None:
    for name, volume in costs.items():
        values = volume[selected]
        correct = values[:, correct_index]
        rank = 1 + np.sum(values < correct[:, None], axis=1)
        other = np.delete(values, correct_index, axis=1)
        row = totals.setdefault(name, {}).setdefault(
            stratum, {"points": 0, "top1": 0, "rank_sum": 0.0, "wins": 0}
        )
        row["points"] += len(values)
        row["top1"] += int(np.sum(rank == 1))
        row["rank_sum"] += float(rank.sum())
        row["wins"] += int(np.sum(correct[:, None] < other))


def summarize(totals: dict, candidate_count: int) -> dict:
    output = {}
    for name, strata in totals.items():
        output[name] = {}
        for stratum, row in strata.items():
            comparisons = row["points"] * (candidate_count - 1)
            output[name][stratum] = {
                "points": row["points"],
                "top1_accuracy": row["top1"] / max(row["points"], 1),
                "mean_rank": row["rank_sum"] / max(row["points"], 1),
                "pairwise_accuracy": row["wins"] / max(comparisons, 1),
            }
    return output


def main() -> None:
    args = parse_args()
    if 0 not in args.offsets:
        raise ValueError("--offsets must contain zero")
    if args.patch_size % 2 != 1:
        raise ValueError("--patch_size must be odd")
    rng = np.random.default_rng(args.seed)
    totals = {}
    per_frame = []
    correct_index = args.offsets.index(0)
    for clip in args.clips:
        dataset_id, keyframe_id = map(int, clip.split(":"))
        data = (
            args.root
            / f"dataset_{dataset_id}"
            / f"keyframe_{keyframe_id}"
            / "data"
        )
        left_paths = sorted((data / "left_rectified").glob("*.png"))
        right_paths = sorted((data / "right_rectified").glob("*.png"))
        disparity_paths = sorted((data / "disparity").glob("*.png"))
        for frame_index, paths in enumerate(
            zip(left_paths, right_paths, disparity_paths)
        ):
            if frame_index >= args.frames_per_clip:
                break
            left = read_rgb(paths[0], args.width)
            right = read_rgb(paths[1], args.width)
            disparity = read_disparity(paths[2], left.shape[:2])
            costs, discrepancy = candidate_costs(
                left,
                right,
                disparity,
                list(args.offsets),
                args.patch_size,
            )
            margin = args.patch_size // 2 + int(max(abs(x) for x in args.offsets))
            grid_x = np.arange(disparity.shape[1])[None]
            valid = (
                (disparity > 0)
                & (grid_x - disparity >= margin)
                & (grid_x < disparity.shape[1] - margin)
            )
            candidates = np.flatnonzero(valid)
            if len(candidates) > args.points_per_frame:
                candidates = rng.choice(
                    candidates, args.points_per_frame, replace=False
                )
            sampled_discrepancy = discrepancy.ravel()[candidates]
            threshold = np.median(sampled_discrepancy)
            strata = {
                "all": candidates,
                "low_discrepancy": candidates[
                    sampled_discrepancy <= threshold
                ],
                "high_discrepancy": candidates[
                    sampled_discrepancy > threshold
                ],
            }
            for stratum, selected in strata.items():
                update_counts(
                    totals,
                    costs,
                    np.unravel_index(selected, disparity.shape),
                    correct_index,
                    stratum,
                )
            per_frame.append(
                {
                    "clip": clip,
                    "frame": frame_index,
                    "points": len(candidates),
                    "discrepancy_median": float(threshold),
                }
            )
            print(
                f"{clip} frame {frame_index}: {len(candidates)} points, "
                f"median discrepancy {threshold:.3f}",
                flush=True,
            )
    output = {
        "config": vars(args),
        "metrics": summarize(totals, len(args.offsets)),
        "per_frame": per_frame,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, default=str) + "\n"
    )
    print(json.dumps(output["metrics"], indent=2))


if __name__ == "__main__":
    main()
