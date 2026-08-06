"""Select KMM or calibrated Metric Anything using stereo ZNCC energy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from evaluate_fast_bida_selector import (
    grayscale,
    load_image,
    projection,
    window_mask,
    zncc_cost,
)


WINDOW = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--kmm_root", type=Path, required=True)
    parser.add_argument("--metric_root", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def energy(
    left: torch.Tensor,
    right: torch.Tensor,
    disparity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    grid, visible, projected_x = projection(disparity)
    warped_right = F.grid_sample(
        right[None],
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )[0]
    valid = window_mask(visible, projected_x, WINDOW)
    cost, reliable = zncc_cost(left, warped_right, valid, WINDOW)
    return cost, valid & reliable


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    for clip in args.clips:
        data_dir = args.data_root / clip / "data"
        left_paths = sorted((data_dir / "left_rectified").glob("*.png"))
        right_paths = sorted((data_dir / "right_rectified").glob("*.png"))
        output_dir = args.output_root / clip
        output_dir.mkdir(parents=True, exist_ok=True)
        selection_fractions = []

        for index in range(args.max_frames):
            left = grayscale(load_image(left_paths[index]))
            right = grayscale(load_image(right_paths[index]))
            filename = f"disparity_{index:05d}.npy"
            kmm = torch.from_numpy(
                np.load(args.kmm_root / clip / filename).astype(np.float32)
            ).cuda()
            metric = torch.from_numpy(
                np.load(args.metric_root / clip / filename).astype(np.float32)
            ).cuda()
            kmm_cost, kmm_valid = energy(left, right, kmm)
            metric_cost, metric_valid = energy(left, right, metric)
            use_metric = (
                kmm_valid & metric_valid & (metric_cost < kmm_cost)
            )
            output = torch.where(use_metric, metric, kmm)
            np.save(output_dir / filename, output.cpu().numpy())
            selection_fractions.append(float(use_metric.float().mean()))

        (output_dir / "selection.json").write_text(
            json.dumps(
                {"metric_selection_fraction": selection_fractions},
                indent=2,
            )
            + "\n"
        )
        print(
            f"{clip}: selected Metric Anything at "
            f"{100 * np.mean(selection_fractions):.2f}% of pixels",
            flush=True,
        )


if __name__ == "__main__":
    main()
