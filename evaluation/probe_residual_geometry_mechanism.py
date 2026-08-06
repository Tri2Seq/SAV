"""Localize residual-geometry gains by L/R photometric inconsistency."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from probe_lr_error_link import lr_discrepancy
from probe_ppm_sparse_posterior import (
    RELEASED_CHECKPOINT_SHA256, file_sha256, load_model, predict_same_run,
    read_clip,
)
from train_ppm_residual_geometry import ResidualGeometry, clip_root, install_adapter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ppmstereo_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    return parser.parse_args()


def gradient_discrepancy(
    image_left: np.ndarray, image_right: np.ndarray, disparity: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    left = cv2.cvtColor(image_left, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    right = cv2.cvtColor(image_right, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    left_gradient = np.stack(
        (cv2.Sobel(left, cv2.CV_32F, 1, 0), cv2.Sobel(left, cv2.CV_32F, 0, 1)),
        axis=-1,
    )
    right_gradient = np.stack(
        (cv2.Sobel(right, cv2.CV_32F, 1, 0), cv2.Sobel(right, cv2.CV_32F, 0, 1)),
        axis=-1,
    )
    height, width = disparity.shape
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32), indexing="ij",
    )
    map_x = xx - disparity
    warped = np.stack(
        [cv2.remap(right_gradient[..., channel], map_x, yy, cv2.INTER_LINEAR)
         for channel in range(2)], axis=-1,
    )
    norm_left = np.linalg.norm(left_gradient, axis=-1)
    norm_right = np.linalg.norm(warped, axis=-1)
    discrepancy = np.linalg.norm(left_gradient - warped, axis=-1) / (
        norm_left + norm_right + 1e-3
    )
    valid = (
        (map_x >= 1) & (map_x < width - 1)
        & ((norm_left + norm_right) > 0.02)
        & np.isfinite(discrepancy)
    )
    return discrepancy, valid


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if file_sha256(args.checkpoint) != RELEASED_CHECKPOINT_SHA256:
        raise ValueError("mechanism probe requires the released checkpoint")
    if any(int(clip[1]) > 7 for clip in args.clips):
        raise ValueError("datasets8--9 are locked final tests")

    adapter = ResidualGeometry().cuda().eval()
    install_adapter(adapter, args.ppmstereo_root)
    model = load_model(args)
    trained_state = torch.load(args.adapter, map_location="cuda", weights_only=True)
    thresholds = np.log1p(np.array([0.0, 0.1, 0.25, 0.5, 1.0, np.inf]))
    totals = [
        {"pixels": 0, "baseline_epe": 0.0, "adapted_epe": 0.0,
         "baseline_bad2": 0, "adapted_bad2": 0}
        for _ in range(len(thresholds) - 1)
    ]
    gradient_thresholds = np.array([0.0, 0.1, 0.25, 0.5, 0.75, np.inf])
    gradient_totals = [
        {"pixels": 0, "baseline_epe": 0.0, "adapted_epe": 0.0,
         "baseline_bad2": 0, "adapted_bad2": 0}
        for _ in range(len(gradient_thresholds) - 1)
    ]
    per_clip = {}

    for clip in args.clips:
        left, right, targets, frame_ids = read_clip(args.data_root, clip, 20, 512)
        adapter.gates.zero_()
        baseline = predict_same_run(model, left, right, targets[0].shape, 20)
        adapter.load_state_dict(trained_state)
        adapted = predict_same_run(model, left, right, targets[0].shape, 20)
        root = clip_root(args.data_root, clip)
        left_paths = {path.name: path for path in (root / "left_rectified").glob("*.png")}
        right_paths = {path.name: path for path in (root / "right_rectified").glob("*.png")}
        clip_base = []
        clip_adapted = []
        for frame, frame_id in enumerate(frame_ids):
            image_left = cv2.imread(str(left_paths[frame_id]), cv2.IMREAD_COLOR)
            image_right = cv2.imread(str(right_paths[frame_id]), cv2.IMREAD_COLOR)
            target = targets[frame]
            target_valid = np.isfinite(target) & (target > 0)
            discrepancy, photo_valid = lr_discrepancy(
                image_left, image_right, target, target_valid, 2.2
            )
            base_error = np.abs(baseline[frame] - target)
            adapted_error = np.abs(adapted[frame] - target)
            valid = target_valid & photo_valid & np.isfinite(base_error) & np.isfinite(adapted_error)
            clip_base.append(base_error[valid].mean())
            clip_adapted.append(adapted_error[valid].mean())
            for index, (low, high) in enumerate(zip(thresholds[:-1], thresholds[1:])):
                selected = valid & (discrepancy >= low) & (discrepancy < high)
                count = int(selected.sum())
                if not count:
                    continue
                totals[index]["pixels"] += count
                totals[index]["baseline_epe"] += float(base_error[selected].sum())
                totals[index]["adapted_epe"] += float(adapted_error[selected].sum())
                totals[index]["baseline_bad2"] += int((base_error[selected] > 2).sum())
                totals[index]["adapted_bad2"] += int((adapted_error[selected] > 2).sum())
            gradient_disc, gradient_valid = gradient_discrepancy(
                image_left, image_right, target
            )
            gradient_valid &= (
                target_valid & np.isfinite(base_error) & np.isfinite(adapted_error)
            )
            for index, (low, high) in enumerate(
                zip(gradient_thresholds[:-1], gradient_thresholds[1:])
            ):
                selected = gradient_valid & (gradient_disc >= low) & (gradient_disc < high)
                count = int(selected.sum())
                if not count:
                    continue
                gradient_totals[index]["pixels"] += count
                gradient_totals[index]["baseline_epe"] += float(base_error[selected].sum())
                gradient_totals[index]["adapted_epe"] += float(adapted_error[selected].sum())
                gradient_totals[index]["baseline_bad2"] += int((base_error[selected] > 2).sum())
                gradient_totals[index]["adapted_bad2"] += int((adapted_error[selected] > 2).sum())
        per_clip[clip] = {
            "baseline_epe": float(np.mean(clip_base)),
            "adapted_epe": float(np.mean(clip_adapted)),
        }

    def summarize_bins(labels: tuple[str, ...], values: list[dict]) -> list[dict]:
        bins = []
        for label, total in zip(labels, values):
            pixels = total["pixels"]
            baseline_epe = total["baseline_epe"] / pixels
            adapted_epe = total["adapted_epe"] / pixels
            bins.append({
            "brightness_difference": label,
            "pixels": pixels,
            "baseline_epe": baseline_epe,
            "adapted_epe": adapted_epe,
            "epe_gain_percent": 100.0 * (baseline_epe - adapted_epe) / baseline_epe,
            "baseline_bad2": 100.0 * total["baseline_bad2"] / pixels,
            "adapted_bad2": 100.0 * total["adapted_bad2"] / pixels,
            })
        return bins

    bins = summarize_bins(
        ("0--10%", "10--25%", "25--50%", "50--100%", ">100%"), totals
    )
    gradient_bins = summarize_bins(
        ("0--0.1", "0.1--0.25", "0.25--0.5", "0.5--0.75", ">0.75"),
        gradient_totals,
    )
    for item in gradient_bins:
        item["gradient_discrepancy"] = item.pop("brightness_difference")
    result = {
        "checkpoint_sha256": RELEASED_CHECKPOINT_SHA256,
        "adapter": str(args.adapter),
        "gates": adapter.gates.detach().cpu().tolist(),
        "clips": per_clip,
        "photometric_bins": bins,
        "gradient_discrepancy_bins": gradient_bins,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
