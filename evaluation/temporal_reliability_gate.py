"""Utilities for a clip-constant SAV/DEFOM reliability field."""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn


SCARED_DISPARITY_SCALE = 128.0


def numeric_key(path: Path) -> int:
    values = re.findall(r"\d+", path.stem)
    return int(values[-1]) if values else -1


def read_split(path: Path) -> list[tuple[int, int]]:
    keys = []
    for line in path.read_text().splitlines():
        match = re.search(r"dataset(\d+)/keyframe(\d+)", line)
        if match:
            keys.append(tuple(map(int, match.groups())))
    if not keys:
        raise RuntimeError(f"No SCARED keyframes found in {path}")
    return keys


def prediction_stack(path: Path, max_frames: int) -> np.ndarray:
    paths = sorted(path.glob("disparity_*.npy"), key=numeric_key)[:max_frames]
    if len(paths) != max_frames:
        raise RuntimeError(
            f"Need {max_frames} predictions in {path}, found {len(paths)}"
        )
    return np.stack(
        [np.load(item).astype(np.float32).squeeze() for item in paths]
    )


def resize_disparity(
    disparities: np.ndarray, height: int, width: int
) -> np.ndarray:
    native_width = disparities.shape[-1]
    resized = np.stack(
        [
            cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
            for frame in disparities
        ]
    )
    return resized * (width / native_width)


def photometric_features(
    left_paths: list[Path],
    right_paths: list[Path],
    primary: np.ndarray,
    correction: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = correction.shape
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    residuals = [np.zeros_like(correction), np.zeros_like(correction)]
    counts = [np.zeros_like(correction), np.zeros_like(correction)]
    for index, (left_path, right_path) in enumerate(
        zip(left_paths, right_paths)
    ):
        left = cv2.imread(str(left_path), cv2.IMREAD_GRAYSCALE)
        right = cv2.imread(str(right_path), cv2.IMREAD_GRAYSCALE)
        if left is None or right is None:
            raise IOError(f"Could not read {left_path} or {right_path}")
        left = cv2.resize(left, (width, height)).astype(np.float32) / 255.0
        right = cv2.resize(right, (width, height)).astype(np.float32) / 255.0
        left_gradient = cv2.magnitude(
            cv2.Sobel(left, cv2.CV_32F, 1, 0),
            cv2.Sobel(left, cv2.CV_32F, 0, 1),
        )
        right_gradient = cv2.magnitude(
            cv2.Sobel(right, cv2.CV_32F, 1, 0),
            cv2.Sobel(right, cv2.CV_32F, 0, 1),
        )
        for candidate_index, disparity in enumerate(
            (primary[index], primary[index] + correction)
        ):
            map_x = grid_x - disparity.astype(np.float32)
            valid = (map_x >= 0) & (map_x <= width - 1)
            warped = cv2.remap(
                right_gradient,
                map_x,
                grid_y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
            residual = np.abs(left_gradient - warped) / (
                left_gradient + warped + 1e-3
            )
            residuals[candidate_index] += np.where(valid, residual, 0)
            counts[candidate_index] += valid
    return tuple(
        residual / np.maximum(count, 1)
        for residual, count in zip(residuals, counts)
    )


def build_clip(
    keyframe_dir: Path,
    primary_dir: Path,
    secondary_dir: Path,
    height: int,
    width: int,
    max_frames: int,
    with_ground_truth: bool,
) -> dict[str, np.ndarray]:
    data_dir = keyframe_dir / "data"
    left_paths = sorted(
        (data_dir / "left_rectified").glob("*.png"), key=numeric_key
    )[:max_frames]
    right_paths = sorted(
        (data_dir / "right_rectified").glob("*.png"), key=numeric_key
    )[:max_frames]
    if len(left_paths) != max_frames or len(right_paths) != max_frames:
        raise RuntimeError(f"Incomplete stereo clip in {keyframe_dir}")

    primary_native = prediction_stack(primary_dir, max_frames)
    secondary_native = prediction_stack(secondary_dir, max_frames)
    primary = resize_disparity(primary_native, height, width)
    secondary = resize_disparity(secondary_native, height, width)
    difference = secondary - primary
    correction = difference.mean(axis=0)
    residual_primary, residual_corrected = photometric_features(
        left_paths, right_paths, primary, correction
    )
    features = np.stack(
        [
            primary.mean(axis=0) / width,
            secondary.mean(axis=0) / width,
            correction / width,
            np.abs(correction) / width,
            difference.std(axis=0) / width,
            residual_primary,
            residual_corrected,
            (residual_primary - residual_corrected)
            / (residual_primary + residual_corrected + 1e-3),
        ]
    ).astype(np.float32)
    output = {
        "features": features,
        "primary": primary.astype(np.float32),
        "correction": correction.astype(np.float32),
    }
    if with_ground_truth:
        gt_paths = sorted(
            (data_dir / "disparity").glob("*.png"), key=numeric_key
        )[:max_frames]
        if len(gt_paths) != max_frames:
            raise RuntimeError(f"Incomplete disparity clip in {keyframe_dir}")
        ground_truth = np.stack(
            [
                cv2.resize(
                    cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(
                        np.float32
                    )
                    / SCARED_DISPARITY_SCALE,
                    (width, height),
                    interpolation=cv2.INTER_NEAREST,
                )
                * (width / primary_native.shape[-1])
                for path in gt_paths
            ]
        )
        output["ground_truth"] = ground_truth.astype(np.float32)
        output["valid"] = (
            (ground_truth > 0) & np.isfinite(primary) & (primary > 0)
        )
    return output


class TemporalReliabilityGate(nn.Module):
    """Small spatial gate, initialized to the fixed 0.5 fusion."""

    def __init__(self, input_channels: int = 8, hidden_channels: int = 16):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(input_channels, hidden_channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.network(features))
