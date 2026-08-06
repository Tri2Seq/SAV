"""Generate a real multi-frame SCARED comparison strip for Chapter 4."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from paper_plot_style import configure, ensure_parent


SCARED_SCALE = 128.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--framewise", type=Path, required=True)
    parser.add_argument("--proposed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, nargs="+", default=[0, 4, 9, 14, 19])
    return parser.parse_args()


def load_prediction(path: Path, shape: tuple[int, int]) -> np.ndarray:
    prediction = np.load(path).astype(np.float32).squeeze()
    if prediction.shape != shape:
        old_width = prediction.shape[1]
        prediction = cv2.resize(
            prediction, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR
        )
        prediction *= shape[1] / old_width
    return prediction


def main() -> None:
    args = parse_args()
    configure()

    rows = []
    for frame in args.frames:
        rgb = cv2.cvtColor(
            cv2.imread(
                str(args.clip / "data/left_rectified" / f"{frame:06d}.png")
            ),
            cv2.COLOR_BGR2RGB,
        )
        gt = (
            cv2.imread(
                str(args.clip / "data/disparity" / f"{frame:06d}.png"),
                cv2.IMREAD_UNCHANGED,
            ).astype(np.float32)
            / SCARED_SCALE
        )
        framewise = load_prediction(
            args.framewise / f"disparity_{frame:05d}.npy", gt.shape
        )
        proposed = load_prediction(
            args.proposed / f"disparity_{frame:05d}.npy", gt.shape
        )
        rows.append((rgb, gt, framewise, proposed))

    valid_values = np.concatenate(
        [gt[gt > 0] for _, gt, _, _ in rows]
    )
    disparity_low, disparity_high = np.percentile(valid_values, [1, 99])
    fig, axes = plt.subplots(
        6,
        len(rows),
        figsize=(11.4, 8.3),
        gridspec_kw={"wspace": 0.015, "hspace": 0.04},
    )
    disparity_image = None
    error_image = None
    row_labels = [
        "RGB",
        "GT disp.",
        "LAS2-S",
        "KMM (ours)",
        "LAS2-S $|e_d|$",
        "KMM $|e_d|$",
    ]
    for column, (rgb, gt, framewise, proposed) in enumerate(rows):
        valid = gt > 0
        panels = [
            rgb,
            np.ma.masked_where(~valid, gt),
            np.ma.masked_where(~valid, framewise),
            np.ma.masked_where(~valid, proposed),
            np.ma.masked_where(~valid, np.abs(framewise - gt)),
            np.ma.masked_where(~valid, np.abs(proposed - gt)),
        ]
        for row, panel in enumerate(panels):
            ax = axes[row, column]
            if row == 0:
                ax.imshow(panel)
            elif row < 4:
                disparity_image = ax.imshow(
                    panel,
                    cmap="turbo",
                    vmin=disparity_low,
                    vmax=disparity_high,
                )
            else:
                error_image = ax.imshow(
                    panel, cmap="magma", vmin=0, vmax=4.0
                )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if column == 0:
                ax.set_ylabel(row_labels[row], rotation=90, labelpad=5)
            if row == 0:
                ax.set_xlabel(f"$t={args.frames[column]}$", labelpad=2)
                ax.xaxis.set_label_position("top")

    disparity_bar = fig.colorbar(
        disparity_image,
        ax=axes[1:4, :].ravel().tolist(),
        fraction=0.012,
        pad=0.008,
        aspect=45,
    )
    disparity_bar.set_label("Disparity (px)")
    error_bar = fig.colorbar(
        error_image,
        ax=axes[4:6, :].ravel().tolist(),
        fraction=0.012,
        pad=0.008,
        aspect=25,
    )
    error_bar.set_label("Error (px)")
    ensure_parent(args.output)
    fig.savefig(args.output, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
