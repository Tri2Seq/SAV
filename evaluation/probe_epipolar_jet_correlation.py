"""Test whether integrable epipolar paths improve frozen SAV evidence."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from stereoanyvideo.evaluation.probe_apct_candidate_recall import (
    extract_features,
    load_checkpoint,
    load_images,
)
from stereoanyvideo.models.core.corr import AAPC
from stereoanyvideo.models.core.stereoanyvideo import StereoAnyVideo


SCARED_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared_processed"
)
CLIPS = ("d3_k3", "d4_k3", "d5_k1")
OFFSETS = (-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0)
PATCH_RADIUS = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--cache_dir",
        type=Path,
        default=Path("predictions/temporal_gate_cache/val"),
    )
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def clip_keyframe(clip: str) -> Path:
    match = re.fullmatch(r"d(\d+)_k(\d+)", clip)
    if match is None:
        raise ValueError(f"Invalid clip name: {clip}")
    dataset, keyframe = match.groups()
    return SCARED_ROOT / f"dataset_{dataset}" / f"keyframe_{keyframe}"


def fixed_jet_paths(device: torch.device) -> torch.Tensor:
    offsets = torch.arange(-PATCH_RADIUS, PATCH_RADIUS + 1, device=device)
    slopes = (-0.50, -0.25, 0.0, 0.25, 0.50)
    curvatures = (-0.10, 0.0, 0.10)
    paths = []
    for slope in slopes:
        for curvature in curvatures:
            right = torch.round(
                offsets
                - slope * offsets
                - 0.5 * curvature * offsets.square()
            ).clamp(-PATCH_RADIUS, PATCH_RADIUS)
            paths.append(right.long() + PATCH_RADIUS)
    return torch.unique(torch.stack(paths), dim=0)


def shuffled_paths(count: int, device: torch.device) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(0)
    paths = []
    while len(paths) < count:
        right = torch.randint(
            0,
            2 * PATCH_RADIUS + 1,
            (2 * PATCH_RADIUS + 1,),
            generator=generator,
        )
        right[PATCH_RADIUS] = PATCH_RADIUS
        if not any(torch.equal(right, path) for path in paths):
            paths.append(right)
    return torch.stack(paths).to(device)


def oracle_paths(
    disparity: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    width = disparity.shape[-1]
    padded_disparity = F.pad(
        disparity[:, None],
        (PATCH_RADIUS, PATCH_RADIUS, 0, 0),
        mode="replicate",
    )[:, 0]
    padded_valid = F.pad(
        valid[:, None].float(),
        (PATCH_RADIUS, PATCH_RADIUS, 0, 0),
        mode="constant",
    )[:, 0].bool()
    local_disparity = torch.stack(
        [
            padded_disparity[:, :, index : index + width]
            for index in range(2 * PATCH_RADIUS + 1)
        ],
        dim=1,
    )
    local_valid = torch.stack(
        [
            padded_valid[:, :, index : index + width]
            for index in range(2 * PATCH_RADIUS + 1)
        ],
        dim=1,
    )
    left_offsets = torch.arange(
        -PATCH_RADIUS,
        PATCH_RADIUS + 1,
        device=disparity.device,
    ).view(1, -1, 1, 1)
    right_offsets = (
        left_offsets - (local_disparity - disparity[:, None])
    )
    path_valid = (
        local_valid.all(dim=1)
        & (right_offsets >= -PATCH_RADIUS).all(dim=1)
        & (right_offsets <= PATCH_RADIUS).all(dim=1)
    )
    indices = (
        right_offsets.round()
        .clamp(-PATCH_RADIUS, PATCH_RADIUS)
        .long()
        + PATCH_RADIUS
    )
    return indices, path_valid


def path_score(
    matrix: torch.Tensor,
    paths: torch.Tensor,
) -> torch.Tensor:
    path_count = paths.shape[0]
    left = torch.arange(
        2 * PATCH_RADIUS + 1,
        device=matrix.device,
    )[None].expand(path_count, -1)
    values = matrix[:, left, paths]
    return values.mean(dim=2).max(dim=1).values


def oracle_path_score(
    matrix: torch.Tensor,
    paths: torch.Tensor,
) -> torch.Tensor:
    spatial = matrix.permute(0, 3, 4, 1, 2)
    indices = paths.permute(0, 2, 3, 1).unsqueeze(-1)
    return torch.gather(spatial, -1, indices).squeeze(-1).mean(dim=-1)


def summarize(scores: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    scores = scores.permute(0, 2, 3, 1)[mask]
    zero = OFFSETS.index(0.0)
    negative = torch.cat((scores[:, :zero], scores[:, zero + 1 :]), dim=1)
    positive = scores[:, zero]
    return {
        "pixels": int(scores.shape[0]),
        "top1_accuracy": float((scores.argmax(dim=1) == zero).float().mean()),
        "pairwise_accuracy": float(
            (positive[:, None] > negative).float().mean()
        ),
        "mean_margin": float((positive - negative.max(dim=1).values).mean()),
    }


@torch.inference_mode()
def evaluate_clip(
    model: StereoAnyVideo,
    clip: str,
    cache_dir: Path,
    max_frames: int,
) -> dict:
    cache = np.load(cache_dir / f"{clip}.npz")
    frames = min(max_frames, cache["ground_truth"].shape[0])
    target = torch.from_numpy(cache["ground_truth"][:frames]).cuda().float()
    valid = torch.from_numpy(cache["valid"][:frames]).cuda().bool()
    height, width = target.shape[-2:]
    left, right = load_images(
        clip_keyframe(clip),
        frames,
        height,
        width,
    )
    left_feature, right_feature = extract_features(model, left, right)
    feature_height, feature_width = left_feature.shape[-2:]
    scale = feature_width / width
    feature_weight = F.interpolate(
        valid[:, None].float(),
        (feature_height, feature_width),
        mode="bilinear",
        align_corners=True,
    )
    feature_target = (
        F.interpolate(
            (target * valid)[:, None],
            (feature_height, feature_width),
            mode="bilinear",
            align_corners=True,
        )
        / feature_weight.clamp_min(1e-6)
    )[:, 0] * scale
    feature_valid = F.interpolate(
        valid[:, None].float(),
        (feature_height, feature_width),
        mode="nearest",
    )[:, 0].bool()
    exact_paths, path_valid = oracle_paths(feature_target, feature_valid)
    fixed_paths = fixed_jet_paths(left_feature.device)
    random_paths = shuffled_paths(fixed_paths.shape[0], left_feature.device)

    yy, xx = torch.meshgrid(
        torch.arange(feature_height, device=left_feature.device),
        torch.arange(feature_width, device=left_feature.device),
        indexing="ij",
    )
    right_center = xx[None] - feature_target
    support = (
        feature_valid
        & (xx >= PATCH_RADIUS)
        & (xx < feature_width - PATCH_RADIUS)
        & (right_center >= PATCH_RADIUS)
        & (right_center < feature_width - PATCH_RADIUS)
    )
    oracle_support = support & path_valid

    method_scores = {
        name: []
        for name in ("center", "diagonal", "fixed_jet", "shuffled", "oracle_jet")
    }
    diagonal = torch.arange(2 * PATCH_RADIUS + 1, device=left_feature.device)
    for offset in OFFSETS:
        flow = feature_target.new_zeros(
            frames,
            2,
            feature_height,
            feature_width,
        )
        flow[:, 0] = feature_target + offset * scale
        correlation = AAPC(left_feature, right_feature).correlation(
            left_feature,
            right_feature,
            flow,
            small_patch=False,
        )
        matrix = (
            correlation.unflatten(1, (4, 81))
            .unflatten(2, (9, 9))
            .mean(dim=1)
        )
        method_scores["center"].append(
            matrix[:, PATCH_RADIUS, PATCH_RADIUS]
        )
        method_scores["diagonal"].append(
            matrix[:, diagonal, diagonal].mean(dim=1)
        )
        method_scores["fixed_jet"].append(path_score(matrix, fixed_paths))
        method_scores["shuffled"].append(path_score(matrix, random_paths))
        method_scores["oracle_jet"].append(
            oracle_path_score(matrix, exact_paths)
        )

    metrics = {}
    for method, values in method_scores.items():
        method_mask = oracle_support if method == "oracle_jet" else support
        metrics[method] = summarize(torch.stack(values, dim=1), method_mask)
    baseline_top1 = max(
        metrics["center"]["top1_accuracy"],
        metrics["diagonal"]["top1_accuracy"],
    )
    baseline_pairwise = max(
        metrics["center"]["pairwise_accuracy"],
        metrics["diagonal"]["pairwise_accuracy"],
    )
    return {
        "feature_shape": [feature_height, feature_width],
        "fixed_path_count": int(fixed_paths.shape[0]),
        "metrics": metrics,
        "fixed_vs_strongest_baseline": {
            "top1_accuracy": (
                metrics["fixed_jet"]["top1_accuracy"] - baseline_top1
            ),
            "pairwise_accuracy": (
                metrics["fixed_jet"]["pairwise_accuracy"]
                - baseline_pairwise
            ),
        },
    }


def main() -> None:
    args = parse_args()
    model = StereoAnyVideo(mixed_precision=False)
    load_checkpoint(model, args.checkpoint)
    model.cuda().eval()
    clips = {
        clip: evaluate_clip(model, clip, args.cache_dir, args.max_frames)
        for clip in CLIPS
    }
    fixed_top1 = float(np.mean(
        [
            row["metrics"]["fixed_jet"]["top1_accuracy"]
            for row in clips.values()
        ]
    ))
    shuffled_top1 = float(np.mean(
        [
            row["metrics"]["shuffled"]["top1_accuracy"]
            for row in clips.values()
        ]
    ))
    baseline_top1 = float(np.mean(
        [
            row["metrics"]["center"]["top1_accuracy"]
            if row["metrics"]["center"]["top1_accuracy"]
            >= row["metrics"]["diagonal"]["top1_accuracy"]
            else row["metrics"]["diagonal"]["top1_accuracy"]
            for row in clips.values()
        ]
    ))
    fixed_gain = fixed_top1 - baseline_top1
    shuffled_gain = shuffled_top1 - baseline_top1
    gates = {
        "top1_improves_5_points_on_every_clip": bool(all(
            row["fixed_vs_strongest_baseline"]["top1_accuracy"] >= 0.05
            for row in clips.values()
        )),
        "pairwise_improves_5_points_on_every_clip": bool(all(
            row["fixed_vs_strongest_baseline"]["pairwise_accuracy"] >= 0.05
            for row in clips.values()
        )),
        "shuffled_retains_at_most_20_percent_of_gain": bool(
            fixed_gain > 0
            and shuffled_gain <= 0.2 * fixed_gain
        ),
    }
    output = {
        "protocol": {
            "clips": list(CLIPS),
            "candidate_offsets_full_resolution_px": list(OFFSETS),
            "checkpoint": str(args.checkpoint),
            "max_frames": args.max_frames,
            "selection": "held only; dataset 8/9 not accessed",
        },
        "clips": clips,
        "macro": {
            "strongest_baseline_top1_accuracy": baseline_top1,
            "fixed_jet_top1_accuracy": fixed_top1,
            "shuffled_top1_accuracy": shuffled_top1,
            "fixed_top1_gain": fixed_gain,
            "shuffled_top1_gain": shuffled_gain,
        },
        "gates": gates,
        "gate_pass": all(gates.values()),
    }
    rendered = json.dumps(output, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
