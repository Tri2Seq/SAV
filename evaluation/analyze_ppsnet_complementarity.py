"""Measure whether a bounded PPSNet proposal complements a stereo anchor."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from fuse_ppsnet_prior import align_prior


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--anchor_root", type=Path, required=True)
    parser.add_argument("--pps_root", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_delta", type=float, default=2.0)
    parser.add_argument("--fixed_alpha", type=float, default=0.1)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def add(stats: dict, name: str, mask: np.ndarray, target: np.ndarray,
        anchor: np.ndarray, candidate: np.ndarray, fixed: np.ndarray) -> None:
    if not np.any(mask):
        return
    anchor_error = np.abs(anchor[mask] - target[mask])
    candidate_error = np.abs(candidate[mask] - target[mask])
    fixed_error = np.abs(fixed[mask] - target[mask])
    oracle_error = np.minimum(anchor_error, candidate_error)
    row = stats[name]
    row["pixels"] += int(mask.sum())
    row["candidate_wins"] += int((candidate_error < anchor_error).sum())
    for method, error in (
        ("anchor", anchor_error),
        ("candidate", candidate_error),
        ("fixed", fixed_error),
        ("oracle", oracle_error),
    ):
        row[f"{method}_absolute_error"] += float(error.sum())
        row[f"{method}_bad2"] += int((error > 2.0).sum())


def finish(stats: dict) -> dict:
    output = {}
    for name, row in stats.items():
        count = row["pixels"]
        result = {
            "pixels": count,
            "candidate_win_pct": 100.0 * row["candidate_wins"] / count,
        }
        for method in ("anchor", "candidate", "fixed", "oracle"):
            result[method] = {
                "epe": row[f"{method}_absolute_error"] / count,
                "bad2": 100.0 * row[f"{method}_bad2"] / count,
            }
        result["oracle_epe_gain_pct"] = 100.0 * (
            result["anchor"]["epe"] - result["oracle"]["epe"]
        ) / result["anchor"]["epe"]
        result["oracle_bad2_gain_pct"] = 100.0 * (
            result["anchor"]["bad2"] - result["oracle"]["bad2"]
        ) / max(result["anchor"]["bad2"], 1e-8)
        output[name] = result
    return output


def main() -> None:
    args = parse_args()
    stats = defaultdict(lambda: defaultdict(float))
    per_clip = {}
    for clip in args.clips:
        clip_stats = defaultdict(lambda: defaultdict(float))
        dataset, keyframe = clip.lower().split("k")
        frame_root = (
            args.data_root / f"dataset_{int(dataset[1:])}"
            / f"keyframe_{int(keyframe)}" / "data"
        )
        targets = sorted((frame_root / "disparity").glob("*.png"))
        left_paths = sorted((frame_root / "left_rectified").glob("*.png"))
        right_paths = sorted((frame_root / "right_rectified").glob("*.png"))
        for index, target_path in enumerate(targets[:args.max_frames]):
            target = cv2.imread(str(target_path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 128.0
            name = f"disparity_{index:05d}.npy"
            anchor = np.load(args.anchor_root / clip / name).astype(np.float32).squeeze()
            prior = np.load(args.pps_root / clip / name).astype(np.float32).squeeze()
            aligned = align_prior(prior, anchor)
            delta = np.clip(aligned - anchor, -args.max_delta, args.max_delta)
            candidate = anchor + delta
            fixed = anchor + args.fixed_alpha * delta
            left = cv2.imread(str(left_paths[index]), cv2.IMREAD_COLOR)
            right = cv2.imread(str(right_paths[index]), cv2.IMREAD_COLOR)
            gray_left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            gray_right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            yy, xx = np.indices(anchor.shape, dtype=np.float32)
            warped_right = cv2.remap(
                gray_right, xx - anchor, yy, cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan,
            )
            photo = np.abs(gray_left - warped_right)
            gx = cv2.Sobel(gray_left, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray_left, cv2.CV_32F, 0, 1, ksize=3)
            texture = np.sqrt(gx * gx + gy * gy)
            valid = (
                (target > 0) & (anchor > 0) & np.isfinite(anchor)
                & np.isfinite(candidate) & np.isfinite(photo)
            )
            texture_q25 = np.quantile(texture[valid], 0.25)
            photo_q75 = np.quantile(photo[valid], 0.75)
            disparity_q75 = np.quantile(anchor[valid], 0.75)
            saturation = left.max(axis=2) >= 250
            masks = {
                "all": valid,
                "low_texture": valid & (texture <= texture_q25),
                "high_photo_residual": valid & (photo >= photo_q75),
                "saturated": valid & saturation,
                "large_disparity": valid & (anchor >= disparity_q75),
            }
            for stratum, mask in masks.items():
                add(stats, stratum, mask, target, anchor, candidate, fixed)
                add(clip_stats, stratum, mask, target, anchor, candidate, fixed)
        per_clip[clip] = finish(clip_stats)
        print(clip, per_clip[clip]["all"], flush=True)

    result = {
        "max_delta": args.max_delta,
        "fixed_alpha": args.fixed_alpha,
        "aggregate": finish(stats),
        "per_clip": per_clip,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["aggregate"], indent=2))


if __name__ == "__main__":
    main()
