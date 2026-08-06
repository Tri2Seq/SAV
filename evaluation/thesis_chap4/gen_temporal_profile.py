"""Plot equal-clip macro EPE over time on SCARED datasets 8 and 9."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from paper_plot_style import COLORS, configure, ensure_parent


SCARED_SCALE = 128.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--framewise-root", type=Path, required=True)
    parser.add_argument("--proposed-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_frame(target_path: Path, prediction_paths: list[Path]):
    target = (
        cv2.imread(str(target_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
        / SCARED_SCALE
    )
    predictions = []
    for prediction_path in prediction_paths:
        prediction = np.load(prediction_path).astype(np.float32).squeeze()
        if prediction.shape != target.shape:
            old_width = prediction.shape[1]
            prediction = cv2.resize(
                prediction,
                (target.shape[1], target.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
            prediction *= target.shape[1] / old_width
        predictions.append(prediction)
    valid = target > 0
    for prediction in predictions:
        valid &= np.isfinite(prediction) & (prediction > 0)
    errors = [
        float(np.abs(prediction[valid] - target[valid]).mean())
        for prediction in predictions
    ]
    coverage = float(valid.sum() / max((target > 0).sum(), 1))
    return errors, coverage


def main() -> None:
    args = parse_args()
    configure()
    clips = [(dataset, keyframe) for dataset in (8, 9) for keyframe in range(4)]
    framewise_rows = []
    proposed_rows = []
    coverages = []
    for dataset, keyframe in clips:
        clip = args.data_root / f"dataset_{dataset}" / f"keyframe_{keyframe}"
        name = f"d{dataset}k{keyframe}"
        framewise_clip = []
        proposed_clip = []
        for frame in range(20):
            errors, coverage = load_frame(
                clip / "data/disparity" / f"{frame:06d}.png",
                [
                    args.framewise_root
                    / name
                    / f"disparity_{frame:05d}.npy",
                    args.proposed_root
                    / name
                    / f"disparity_{frame:05d}.npy",
                ],
            )
            framewise_clip.append(errors[0])
            proposed_clip.append(errors[1])
            coverages.append(coverage)
        framewise_rows.append(framewise_clip)
        proposed_rows.append(proposed_clip)

    framewise = np.asarray(framewise_rows)
    proposed = np.asarray(proposed_rows)
    frames = np.arange(20)
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for values, label, color in (
        (framewise, "Framewise LAS2-S", COLORS["framewise"]),
        (proposed, "Asymmetric KMM", COLORS["proposed"]),
    ):
        mean = values.mean(axis=0)
        standard_error = values.std(axis=0, ddof=1) / np.sqrt(len(values))
        ax.plot(frames, mean, color=color, linewidth=2.0, label=label)
        ax.fill_between(
            frames,
            mean - standard_error,
            mean + standard_error,
            color=color,
            alpha=0.16,
            linewidth=0,
        )
    ax.set_xlim(0, 19)
    ax.set_xticks([0, 4, 9, 14, 19])
    ax.set_xlabel("Frame index")
    ax.set_ylabel("Equal-clip macro EPE (px)")
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.6)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ensure_parent(args.output)
    fig.savefig(args.output)
    plt.close(fig)
    print(
        "Common-mask valid-GT coverage: "
        f"min={min(coverages) * 100:.4f}%, "
        f"mean={np.mean(coverages) * 100:.4f}%"
    )


if __name__ == "__main__":
    main()
