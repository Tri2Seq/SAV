"""Parameter-free non-oracle pilot for quadrilateral path filtering.

The pilot keeps the frozen SAV disparity plus feature-ranked alternatives and
propagates their probabilities using left- and right-view temporal feature
edges.  Ground truth is used only after filtering for evaluation.
"""

from __future__ import annotations

import argparse
import json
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
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--clip", required=True)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--descriptor_dim", type=int, default=8)
    parser.add_argument("--offset_radius", type=int, default=12)
    parser.add_argument("--tau_left", type=float, default=0.1)
    parser.add_argument("--tau_right", type=float, default=0.1)
    parser.add_argument("--emission_weight", type=float, default=1.0)
    parser.add_argument("--reset", type=float, default=0.3)
    parser.add_argument(
        "--log_odds", type=float, nargs="+", default=[0, 0.5, 1, 2]
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def fixed_project(feature: torch.Tensor, output_dim: int) -> torch.Tensor:
    generator = torch.Generator(device=feature.device).manual_seed(20260727)
    projection = torch.randn(
        output_dim,
        feature.shape[1],
        generator=generator,
        device=feature.device,
    ) / feature.shape[1] ** 0.5
    return F.normalize(
        torch.einsum("dc,tchw->tdhw", projection, feature),
        dim=1,
    )


def sample_candidates(
    feature: torch.Tensor, disparity: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    frames, _, height, width = feature.shape
    candidates = disparity.shape[1]
    yy, xx = torch.meshgrid(
        torch.arange(height, device=feature.device),
        torch.arange(width, device=feature.device),
        indexing="ij",
    )
    x = xx[None, None] - disparity
    y = yy[None, None].expand_as(x)
    grid = torch.stack(
        (
            2 * x / max(width - 1, 1) - 1,
            2 * y / max(height - 1, 1) - 1,
        ),
        dim=-1,
    )
    sampled = F.grid_sample(
        feature[:, None].expand(
            -1, candidates, -1, -1, -1
        ).flatten(0, 1),
        grid.flatten(0, 1),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).unflatten(0, (frames, candidates))
    valid = (grid[..., 0].abs() <= 1) & (grid[..., 1].abs() <= 1)
    return sampled, valid


def shift(
    tensor: torch.Tensor, dx: int, dy: int, value: float = 0
) -> torch.Tensor:
    """Return source(p + [dx,dy]) with zero padding."""
    height, width = tensor.shape[-2:]
    padded = F.pad(tensor, (1, 1, 1, 1), value=value)
    return padded[
        ..., 1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width
    ]


@torch.inference_mode()
def filter_paths(
    left: torch.Tensor,
    right: torch.Tensor,
    center: torch.Tensor,
    offsets: torch.Tensor,
    stereo_score: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    frames, _, height, width = left.shape
    zero_index = int(offsets.abs().argmin())
    ranked = stereo_score.argsort(dim=1, descending=True)
    rank_order = torch.arange(
        ranked.shape[1], device=ranked.device
    )[None, :, None, None].expand_as(ranked)
    alternative_positions = rank_order.masked_fill(
        ranked == zero_index, ranked.shape[1]
    ).argsort(dim=1)[:, : args.k - 1]
    alternatives = torch.gather(ranked, 1, alternative_positions)
    anchor = torch.full_like(alternatives[:, :1], zero_index)
    retained = torch.cat((anchor, alternatives), dim=1)
    retained_score = torch.gather(stereo_score, 1, retained)
    retained_offsets = offsets[retained]
    disparity = center[:, None] + retained_offsets

    descriptor_left = fixed_project(left, args.descriptor_dim)
    descriptor_right = fixed_project(right, args.descriptor_dim)
    right_candidate, right_valid = sample_candidates(
        descriptor_right, disparity
    )
    emission = (
        retained_score - retained_score.mean(dim=1, keepdim=True)
    ) / retained_score.std(dim=1, keepdim=True).clamp_min(1e-4)
    emission = args.emission_weight * emission

    birth = emission.new_full((args.k,), 0.5 / (args.k - 1))
    birth[0] = 0.5
    log_birth = birth.log()[:, None, None]
    alpha = F.log_softmax(log_birth + emission[0], dim=0)
    posterior = [alpha]
    local_offsets = [
        (dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
    ]

    for time in range(1, frames):
        left_logits = []
        for dx, dy in local_offsets:
            previous_left = shift(
                descriptor_left[time - 1], dx, dy
            )
            left_logits.append(
                (descriptor_left[time] * previous_left).sum(dim=0)
                / args.tau_left
            )
        log_motion = torch.stack(left_logits).log_softmax(dim=0)

        continuation = None
        for motion_index, (dx, dy) in enumerate(local_offsets):
            previous_alpha = shift(alpha, dx, dy, value=-1e4)
            previous_right = shift(
                right_candidate[time - 1], dx, dy
            )
            previous_valid = shift(
                right_valid[time - 1].float(), dx, dy
            ) > 0.5
            similarity = torch.einsum(
                "jdhw,kdhw->jkhw",
                previous_right,
                right_candidate[time],
            ) / args.tau_right
            pair_valid = (
                previous_valid[:, None]
                & right_valid[time][None]
            )
            similarity = similarity.masked_fill(~pair_valid, -1e4)
            log_transition = similarity.log_softmax(dim=1)
            message = torch.logsumexp(
                previous_alpha[:, None]
                + log_transition,
                dim=0,
            ) + log_motion[motion_index]
            continuation = (
                message if continuation is None
                else torch.logaddexp(continuation, message)
            )

        log_prior = torch.logaddexp(
            continuation + np.log1p(-args.reset),
            log_birth + np.log(args.reset),
        )
        alpha = F.log_softmax(log_prior + emission[time], dim=0)
        posterior.append(alpha)

    posterior = torch.stack(posterior)
    return disparity, posterior, retained


def evaluate(
    disparity: torch.Tensor,
    posterior: torch.Tensor,
    ground_truth: torch.Tensor,
    valid: torch.Tensor,
    log_odds: list[float],
) -> dict:
    anchor = disparity[:, 0]
    best_alternative_logp, best_alternative = posterior[:, 1:].max(dim=1)
    best_alternative = best_alternative + 1
    result = {}
    for threshold in log_odds:
        use_alternative = (
            best_alternative_logp - posterior[:, 0] > threshold
        )
        choice = torch.where(
            use_alternative,
            best_alternative,
            torch.zeros_like(best_alternative),
        )
        prediction = torch.gather(
            disparity, 1, choice[:, None]
        )[:, 0]
        mask = valid & torch.isfinite(prediction)
        error = (prediction - ground_truth).abs()[mask]
        result[str(threshold)] = {
            "epe": float(error.mean()),
            "bad2": float((error > 2).float().mean() * 100),
            "alternative_coverage": float(
                use_alternative[mask].float().mean() * 100
            ),
        }
    anchor_error = (anchor - ground_truth).abs()[valid]
    result["anchor"] = {
        "epe": float(anchor_error.mean()),
        "bad2": float((anchor_error > 2).float().mean() * 100),
    }
    return result


def main() -> None:
    args = parse_args()
    match = re.fullmatch(r"d(\d+)_k(\d+)", args.clip)
    if match is None:
        raise ValueError("--clip must have form d3_k3")
    dataset_id, keyframe_id = map(int, match.groups())
    cache = np.load(args.cache_dir / f"{args.clip}.npz")
    center_full = torch.from_numpy(cache["primary"]).cuda().float()
    gt_full = torch.from_numpy(cache["ground_truth"]).cuda().float()
    valid_full = torch.from_numpy(cache["valid"]).cuda().bool()
    frames, full_height, full_width = center_full.shape
    left_image, right_image = load_images(
        SCARED_ROOT / f"dataset_{dataset_id}" / f"keyframe_{keyframe_id}",
        frames,
        full_height,
        full_width,
    )

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from stereoanyvideo.models.core.stereoanyvideo import StereoAnyVideo

    model = StereoAnyVideo(mixed_precision=False)
    load_checkpoint(model, args.checkpoint)
    model.cuda().eval()
    left, right = extract_features(model, left_image, right_image)
    feature_height, feature_width = left.shape[-2:]
    scale = feature_width / full_width
    center = F.interpolate(
        center_full[:, None], (feature_height, feature_width),
        mode="bilinear", align_corners=False,
    )[:, 0] * scale
    ground_truth = F.interpolate(
        gt_full[:, None], (feature_height, feature_width), mode="nearest"
    )[:, 0] * scale
    valid = F.interpolate(
        valid_full[:, None].float(),
        (feature_height, feature_width),
        mode="nearest",
    )[:, 0] > 0.5
    offsets_full = torch.arange(
        -args.offset_radius,
        args.offset_radius + 1,
        device="cuda",
        dtype=torch.float32,
    )
    offsets = offsets_full * scale
    score = candidate_scores(left, right, center_full, offsets_full)
    disparity, posterior, _ = filter_paths(
        left, right, center, offsets, score, args
    )
    metrics = evaluate(
        disparity / scale,
        posterior,
        ground_truth / scale,
        valid,
        args.log_odds,
    )
    output = {
        "clip": args.clip,
        "config": vars(args),
        "feature_shape": [feature_height, feature_width],
        "metrics": metrics,
    }
    output["config"] = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in output["config"].items()
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
