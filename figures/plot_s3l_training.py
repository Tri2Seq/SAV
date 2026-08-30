#!/usr/bin/env python3
"""Plot the three S3L optimization stages without mixing their loss scales."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


STAGE_TERMS = {
    1: ("stereo_reconstruction",),
    2: ("temporal_reconstruction", "temporal_consistency", "stereo_guidance"),
    3: ("monocular_kl", "monocular_depth_mse"),
}


def smooth(values: np.ndarray, width: int = 7) -> np.ndarray:
    if values.size < width:
        return values
    padded = np.pad(values, (width // 2, width // 2), mode="edge")
    return np.convolve(padded, np.ones(width) / width, mode="valid")[: values.size]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.log.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("Training log is empty")

    figure, axes = plt.subplots(1, 3, figsize=(16, 4.4), constrained_layout=True)
    steps_per_epoch = max(int(row["step"]) for row in rows)
    stage_titles = {
        1: "Stage 1: stereo geometry",
        2: "Stage 2: temporal supervision",
        3: "Stage 3: dual-teacher distillation",
    }
    colors = ("#1677b8", "#d95f02", "#2a9d55")
    for axis, stage in zip(axes, (1, 2, 3)):
        stage_rows = [row for row in rows if int(row["stage"]) == stage]
        if not stage_rows:
            axis.text(0.5, 0.5, "pending", ha="center", va="center", transform=axis.transAxes)
        else:
            epochs = np.asarray([row["epoch"] + row["step"] / steps_per_epoch for row in stage_rows])
            for color, term in zip(colors, STAGE_TERMS[stage]):
                values = np.asarray([row[term] for row in stage_rows])
                axis.plot(epochs, smooth(values), color=color, linewidth=2, label=term.replace("_", " "))
            axis.legend(frameon=False, fontsize=9)
        axis.set_title(stage_titles[stage], fontweight="bold")
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.2, linewidth=0.7)
        if stage == 1:
            axis.set_ylabel("loss (stage-specific scale)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=240, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
