"""Cache frozen SAV features and local disparity candidates for Quad-PATH."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from probe_apct_candidate_recall import (
    SCARED_ROOT,
    candidate_scores,
    extract_features,
    load_checkpoint,
    load_images,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--feature_cache_dir", type=Path)
    parser.add_argument("--source_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--offset_radius", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = None
    if args.feature_cache_dir is None:
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required without feature cache")
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from stereoanyvideo.models.core.stereoanyvideo import StereoAnyVideo

        model = StereoAnyVideo(mixed_precision=False)
        load_checkpoint(model, args.checkpoint)
        model.cuda().eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    offsets = torch.arange(
        -args.offset_radius,
        args.offset_radius + 1,
        device="cuda",
        dtype=torch.float32,
    )

    for clip in args.clips:
        match = re.fullmatch(r"d(\d+)_k(\d+)", clip)
        if match is None:
            raise ValueError(f"Invalid clip name: {clip}")
        dataset_id, keyframe_id = map(int, match.groups())
        source_path = args.source_dir / f"{clip}.npz"
        source = np.load(source_path)
        center_full = torch.from_numpy(source["primary"]).cuda().float()
        ground_truth_full = torch.from_numpy(
            source["ground_truth"]
        ).cuda().float()
        valid_full = torch.from_numpy(source["valid"]).cuda().bool()
        frames, full_height, full_width = center_full.shape
        if args.feature_cache_dir is not None:
            feature_cache = torch.load(
                args.feature_cache_dir / f"{clip}.pt",
                map_location="cuda",
                weights_only=False,
            )
            left = feature_cache["left_feature"].float()
            right = feature_cache["right_feature"].float()
        else:
            left_image, right_image = load_images(
                SCARED_ROOT
                / f"dataset_{dataset_id}"
                / f"keyframe_{keyframe_id}",
                frames,
                full_height,
                full_width,
            )
            left, right = extract_features(model, left_image, right_image)
        feature_height, feature_width = left.shape[-2:]
        center = F.interpolate(
            center_full[:, None],
            (feature_height, feature_width),
            mode="bilinear",
            align_corners=False,
        )[:, 0]
        ground_truth = F.interpolate(
            ground_truth_full[:, None],
            (feature_height, feature_width),
            mode="nearest",
        )[:, 0]
        valid = F.interpolate(
            valid_full[:, None].float(),
            (feature_height, feature_width),
            mode="nearest",
        )[:, 0] > 0.5
        score = candidate_scores(
            left, right, center_full, offsets
        )
        output = {
            "clip": clip,
            "left_feature": left.half().cpu(),
            "right_feature": right.half().cpu(),
            "center": center.half().cpu(),
            "ground_truth": ground_truth.half().cpu(),
            "valid": valid.cpu(),
            "stereo_score": score.half().cpu(),
            "offsets": offsets.cpu(),
            "full_width": full_width,
            "feature_width": feature_width,
        }
        output_path = args.output_dir / f"{clip}.pt"
        torch.save(output, output_path)
        print(
            f"{output_path} frames={frames} "
            f"features={tuple(left.shape)}"
        )


if __name__ == "__main__":
    main()
