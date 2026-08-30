#!/usr/bin/env python3
"""Visualize the rectification failure that motivates excluding SCARED D4/D5."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection


ACCEPTED = (1, 2, 3, 6, 7)
EXCLUDED = (4, 5)


def load_pair(root: Path, dataset: int, frame: int) -> tuple[np.ndarray, np.ndarray]:
    base = root / f"dataset_{dataset}" / "keyframe_1" / "data"
    left = cv2.imread(str(base / "left_rectified" / f"{frame:06d}.png"), cv2.IMREAD_COLOR)
    right = cv2.imread(str(base / "right_rectified" / f"{frame:06d}.png"), cv2.IMREAD_COLOR)
    if left is None or right is None:
        raise FileNotFoundError(f"Missing D{dataset} frame {frame}")
    left = cv2.cvtColor(cv2.resize(left, (640, 512)), cv2.COLOR_BGR2RGB)
    right = cv2.cvtColor(cv2.resize(right, (640, 512)), cv2.COLOR_BGR2RGB)
    return left, right


def rectified_matches(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    detector = cv2.ORB_create(nfeatures=2500, fastThreshold=10)
    key_left, desc_left = detector.detectAndCompute(cv2.cvtColor(left, cv2.COLOR_RGB2GRAY), None)
    key_right, desc_right = detector.detectAndCompute(cv2.cvtColor(right, cv2.COLOR_RGB2GRAY), None)
    if desc_left is None or desc_right is None:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(desc_left, desc_right)
    records = []
    for match in matches:
        x_left, y_left = key_left[match.queryIdx].pt
        x_right, y_right = key_right[match.trainIdx].pt
        disparity = x_left - x_right
        if 0 <= disparity <= 180 and match.distance <= 60:
            records.append((match.distance, x_left, y_left, x_right, y_right))
    records.sort(key=lambda row: row[0])
    if not records:
        return np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
    array = np.asarray(records, dtype=np.float64)
    return array[:, 1:3], array[:, 3:5], np.abs(array[:, 2] - array[:, 4])


def dataset_residuals(root: Path, dataset: int, frames: int) -> np.ndarray:
    values = []
    for frame in range(frames):
        left, right = load_pair(root, dataset, frame)
        _, _, residual = rectified_matches(left, right)
        values.append(residual)
    return np.concatenate(values)


def add_match_panel(axis: plt.Axes, left: np.ndarray, right: np.ndarray, dataset: int) -> None:
    points_left, points_right, residual = rectified_matches(left, right)
    canvas = np.concatenate((left, right), axis=1)
    axis.imshow(canvas)
    if residual.size:
        count = min(55, residual.size)
        selection = np.linspace(0, residual.size - 1, count).round().astype(int)
        starts = points_left[selection]
        ends = points_right[selection].copy()
        ends[:, 0] += left.shape[1]
        segments = np.stack((starts, ends), axis=1)
        clipped = np.clip(residual[selection], 0, 15)
        axis.add_collection(LineCollection(segments, cmap="coolwarm", array=clipped, linewidths=0.9, alpha=0.88))
    status = "retained" if dataset in ACCEPTED else "excluded"
    axis.set_title(
        f"D{dataset} {status}: median |vertical residual| = {np.median(residual):.1f} px",
        fontsize=12, fontweight="bold",
    )
    axis.text(0.25, -0.035, "left", transform=axis.transAxes, ha="center", va="top", fontsize=10)
    axis.text(0.75, -0.035, "right", transform=axis.transAxes, ha="center", va="top", fontsize=10)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path,
        default=Path("/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared_processed"),
    )
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("figures/scared_calibration_audit.pdf"))
    args = parser.parse_args()

    figure = plt.figure(figsize=(17, 10.5), constrained_layout=True)
    grid = figure.add_gridspec(3, 2, width_ratios=(1.58, 1.0))
    for row, dataset in enumerate((6, 4, 5)):
        add_match_panel(figure.add_subplot(grid[row, 0]), *load_pair(args.root, dataset, 0), dataset)

    axis = figure.add_subplot(grid[:, 1])
    datasets = (*ACCEPTED, *EXCLUDED)
    residuals = [dataset_residuals(args.root, dataset, args.frames) for dataset in datasets]
    parts = axis.violinplot(residuals, positions=np.arange(len(datasets)), showmedians=True, showextrema=False)
    for index, body in enumerate(parts["bodies"]):
        body.set_facecolor("#4c78a8" if datasets[index] in ACCEPTED else "#d1495b")
        body.set_edgecolor("none")
        body.set_alpha(0.78)
    parts["cmedians"].set_color("black")
    parts["cmedians"].set_linewidth(2)
    axis.set_ylim(0, 20)
    axis.set_xticks(np.arange(len(datasets)), [f"D{dataset}" for dataset in datasets])
    axis.set_ylabel("|left-right vertical match residual| (px)")
    axis.set_title(
        f"Fixed first {args.frames} frames, keyframe 1\nD4/D5 violate rectified horizontal correspondence",
        fontsize=14, fontweight="bold",
    )
    axis.grid(axis="y", alpha=0.22)
    axis.spines[["top", "right"]].set_visible(False)
    for index, values in enumerate(residuals):
        axis.text(index, 19.4, f"med {np.median(values):.1f}", ha="center", va="top", fontsize=9)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=300, bbox_inches="tight")
    if args.output.suffix.lower() == ".pdf":
        figure.savefig(args.output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
