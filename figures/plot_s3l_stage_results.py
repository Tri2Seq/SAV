#!/usr/bin/env python3
"""Plot spatial, per-clip, and temporal evidence across the three S3L stages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


STAGE_NAMES = ("Stereo only", "Stereo + video", "Mono + video distillation")
STAGE_KEYS = ("Stage 1 stereo", "Stage 2 stereo-video", "Stage 3 mono-video")
COLORS = ("#7a7f87", "#2274a5", "#d1495b")


def relative_to_stage1(values: list[float], lower_is_better: bool) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    ratio = array / max(abs(array[0]), 1e-12) * 100.0
    return 200.0 - ratio if lower_is_better else ratio


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--temporal", type=Path, nargs=3, required=True, metavar=("STAGE1", "STAGE2", "STAGE3"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    summary = json.loads(args.summary.read_text())
    stages = summary["stages"]
    temporal = [json.loads(path.read_text()) for path in args.temporal]

    figure, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), constrained_layout=True)
    x = np.arange(3)

    spatial_metrics = (
        ("Depth MAE", "depth_mae_mm"),
        ("EPE", "epe_px"),
        ("Bad2", "bad2"),
    )
    offsets = (-0.24, 0.0, 0.24)
    for offset, (label, key), color in zip(offsets, spatial_metrics, ("#2274a5", "#5f9e6e", "#d1495b")):
        values = [stages[name]["macro_equal_clip"][key] for name in STAGE_KEYS]
        axes[0].bar(x + offset, relative_to_stage1(values, True), width=0.22, label=label, color=color)
    axes[0].axhline(100, color="black", linewidth=1)
    axes[0].set_title("Spatial accuracy: stage 1 = 100", fontweight="bold")
    axes[0].set_ylabel("Improvement index (higher is better)")
    axes[0].set_xticks(x, ("Stage 1", "Stage 2", "Stage 3"))
    axes[0].legend(frameon=False, ncol=3, fontsize=9)
    axes[0].grid(axis="y", alpha=0.22)

    clips = sorted(stages[STAGE_KEYS[0]]["per_clip"])
    for clip_index, clip in enumerate(clips):
        values = [stages[name]["per_clip"][clip]["depth_mae_mm"] for name in STAGE_KEYS]
        axes[1].plot(x, values, marker="o", linewidth=1.5, alpha=0.78, label=clip)
    axes[1].set_title("Every test clip follows its own trajectory", fontweight="bold")
    axes[1].set_ylabel("Depth MAE (mm, lower is better)")
    axes[1].set_xticks(x, ("Stage 1", "Stage 2", "Stage 3"))
    axes[1].grid(alpha=0.22)
    axes[1].legend(frameon=False, ncol=2, fontsize=8)

    for offset, metric, color in zip((-0.18, 0.18), ("tcc", "tmc"), ("#6a4c93", "#f28e2b")):
        values = [payload["macro_equal_clip"][metric] for payload in temporal]
        axes[2].bar(x + offset, relative_to_stage1(values, False), width=0.34, label=metric.upper(), color=color)
    axes[2].axhline(100, color="black", linewidth=1)
    axes[2].set_title("Temporal consistency: stage 1 = 100", fontweight="bold")
    axes[2].set_ylabel("Consistency index (higher is better)")
    axes[2].set_xticks(x, ("Stage 1", "Stage 2", "Stage 3"))
    axes[2].legend(frameon=False)
    axes[2].grid(axis="y", alpha=0.22)

    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=300, bbox_inches="tight")
    if args.output.suffix.lower() == ".pdf":
        figure.savefig(args.output.with_suffix(".png"), dpi=240, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()

