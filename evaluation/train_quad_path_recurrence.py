"""Train and evaluate the temporal path term of Quad-PATH."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_quad_path_selector import (
    PathEvidenceNet,
    candidate_indices,
    load_caches,
    soft_improvement_target,
)


class TemporalPathNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.edge = nn.Sequential(
            nn.Linear(6, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.edge[-1].weight)
        nn.init.zeros_(self.edge[-1].bias)

    def forward(self, evidence: torch.Tensor) -> torch.Tensor:
        return self.edge(evidence).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selector_checkpoint", type=Path, required=True)
    parser.add_argument("--path_checkpoint", type=Path)
    parser.add_argument("--train_cache_dir", type=Path, required=True)
    parser.add_argument("--train_clips", nargs="+", required=True)
    parser.add_argument("--eval_cache_dir", type=Path, required=True)
    parser.add_argument("--eval_clips", nargs="+", required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--pixels_per_step", type=int, default=4096)
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--descriptor_dim", type=int, default=16)
    parser.add_argument("--regret_weight", type=float, default=1.0)
    parser.add_argument(
        "--teacher_forcing_probability", type=float, default=0.5
    )
    parser.add_argument("--path_mixture", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def projected_feature(
    selector: PathEvidenceNet, cache: dict, key: str, frame: int
) -> torch.Tensor:
    return F.normalize(
        selector.project(cache[key][frame : frame + 1].float()),
        dim=1,
    )


def local_left_track(
    current: torch.Tensor,
    previous: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _, _, height, width = current.shape
    yy, xx = torch.meshgrid(
        torch.arange(height, device=current.device),
        torch.arange(width, device=current.device),
        indexing="ij",
    )
    motions = [
        (dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
    ]
    grids = []
    for dx, dy in motions:
        grids.append(
            torch.stack(
                (
                    2 * (xx + dx) / max(width - 1, 1) - 1,
                    2 * (yy + dy) / max(height - 1, 1) - 1,
                ),
                dim=-1,
            )
        )
    grids = torch.stack(grids)
    sampled = F.grid_sample(
        previous.expand(len(motions), -1, -1, -1),
        grids,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    similarity = (
        current.expand_as(sampled) * sampled
    ).sum(dim=1)
    best = similarity.argmax(dim=0)
    motion_x = current.new_tensor([x for x, _ in motions])[best]
    motion_y = current.new_tensor([y for _, y in motions])[best]
    track_x = xx.float() + motion_x
    track_y = yy.float() + motion_y
    valid = (
        (track_x >= 0)
        & (track_x <= width - 1)
        & (track_y >= 0)
        & (track_y <= height - 1)
    )
    grid = torch.stack(
        (
            2 * track_x / max(width - 1, 1) - 1,
            2 * track_y / max(height - 1, 1) - 1,
        ),
        dim=-1,
    )
    selected_similarity = torch.gather(
        similarity, 0, best[None]
    )[0]
    return grid, selected_similarity, track_x, valid


def sample_field(field: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    return F.grid_sample(
        field[None],
        grid[None],
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )[0]


def sample_right_candidates(
    right: torch.Tensor,
    candidates: torch.Tensor,
    x_coordinate: torch.Tensor,
    full_width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    count, height, width = candidates.shape
    yy = torch.arange(height, device=right.device)[:, None].expand(
        height, width
    )
    sample_x = x_coordinate[None] - candidates * (
        width / float(full_width)
    )
    sample_y = yy[None].float().expand_as(sample_x)
    grid = torch.stack(
        (
            2 * sample_x / max(width - 1, 1) - 1,
            2 * sample_y / max(height - 1, 1) - 1,
        ),
        dim=-1,
    )
    sampled = F.grid_sample(
        right.expand(count, -1, -1, -1),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    valid = (sample_x >= 0) & (sample_x <= width - 1)
    return sampled, valid


def emission(
    selector: PathEvidenceNet,
    cache: dict,
    frame: int,
    count: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    indices = candidate_indices(cache, frame, count)
    return selector(cache, frame, indices)


def add_temporal_path(
    selector: PathEvidenceNet,
    path_net: TemporalPathNet,
    cache: dict,
    frame: int,
    current_logits: torch.Tensor,
    current_candidates: torch.Tensor,
    previous_logits: torch.Tensor,
    previous_candidates: torch.Tensor,
    shuffle_right_edge: bool = False,
    path_mixture: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    current_left = projected_feature(
        selector, cache, "left_feature", frame
    )
    previous_left = projected_feature(
        selector, cache, "left_feature", frame - 1
    )
    track_grid, left_similarity, track_x, track_valid = local_left_track(
        current_left, previous_left
    )
    previous_candidates = sample_field(previous_candidates, track_grid)
    previous_probability = sample_field(
        previous_logits.softmax(dim=0), track_grid
    )
    previous_probability = previous_probability / previous_probability.sum(
        dim=0, keepdim=True
    ).clamp_min(1e-8)

    current_right = projected_feature(
        selector, cache, "right_feature", frame
    )
    previous_right = projected_feature(
        selector, cache, "right_feature", frame - 1
    )
    if shuffle_right_edge:
        previous_right = previous_right.roll(
            shifts=(11, 17), dims=(-2, -1)
        )
    height, width = current_candidates.shape[-2:]
    xx = torch.arange(width, device=current_right.device)[None].expand(
        height, width
    ).float()
    current_right_candidate, current_valid = sample_right_candidates(
        current_right,
        current_candidates,
        xx,
        cache["full_width"],
    )
    previous_right_candidate, previous_valid = sample_right_candidates(
        previous_right,
        previous_candidates,
        track_x,
        cache["full_width"],
    )
    right_similarity = torch.einsum(
        "kdhw,jdhw->kjhw",
        current_right_candidate,
        previous_right_candidate,
    )
    disparity_difference = (
        current_candidates[:, None] - previous_candidates[None]
    ).abs() / 12.0
    current_offset = (
        current_candidates - cache["center"][frame].float()[None]
    )
    previous_center = sample_field(
        cache["center"][frame - 1].float()[None], track_grid
    )[0]
    previous_offset = previous_candidates - previous_center[None]
    offset_difference = (
        current_offset[:, None] - previous_offset[None]
    ).abs() / 24.0
    current_anchor = torch.zeros_like(right_similarity)
    current_anchor[0] = 1
    previous_anchor = torch.zeros_like(right_similarity)
    previous_anchor[:, 0] = 1
    left_edge = left_similarity[None, None].expand_as(right_similarity)
    edge_evidence = torch.stack(
        (
            right_similarity,
            disparity_difference,
            offset_difference,
            left_edge,
            current_anchor,
            previous_anchor,
        ),
        dim=-1,
    )
    edge_score = path_net(edge_evidence)
    edge_valid = (
        current_valid[:, None]
        & previous_valid[None]
        & track_valid[None, None]
    )
    edge_score = edge_score.masked_fill(~edge_valid, -1e4)
    path_score = torch.logsumexp(
        previous_probability.clamp_min(1e-8).log()[None] + edge_score,
        dim=1,
    )
    path_probability = (current_logits + path_score).softmax(dim=0)
    current_probability = current_logits.softmax(dim=0)
    fused_probability = (
        (1 - path_mixture) * current_probability
        + path_mixture * path_probability
    )
    return fused_probability.clamp_min(1e-8).log(), edge_valid.any(
        dim=(0, 1)
    )


def decision(
    logits: torch.Tensor,
    candidates: torch.Tensor,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = torch.arange(candidates.shape[1], device=logits.device)[:, None]
    columns = torch.arange(
        candidates.shape[2], device=logits.device
    )[None, :]
    alternative_index = logits[1:].argmax(dim=0) + 1
    alternative = candidates[alternative_index, rows, columns]
    log_odds = logits[alternative_index, rows, columns] - logits[0]
    use_alternative = log_odds > threshold
    return torch.where(use_alternative, alternative, candidates[0]), (
        use_alternative
    )


@torch.inference_mode()
def evaluate_mode(
    selector: PathEvidenceNet,
    path_net: TemporalPathNet,
    caches: dict,
    mode: str,
    thresholds: list[float],
    path_mixture: float,
) -> dict:
    collected = {
        threshold: {"error": [], "bad2": [], "coverage": []}
        for threshold in thresholds
    }
    per_clip = {}
    for clip, cache in caches.items():
        clip_errors = {threshold: [] for threshold in thresholds}
        previous_emission = None
        previous_recursive = None
        previous_candidates = None
        for frame in range(cache["center"].shape[0]):
            logits, candidates, geometry_valid = emission(
                selector, cache, frame, selector.candidate_count
            )
            if frame == 0 or mode == "per_frame":
                fused = logits
            else:
                state = (
                    previous_recursive
                    if mode in {"recursive", "shuffled"}
                    else previous_emission
                )
                fused, temporal_valid = add_temporal_path(
                    selector,
                    path_net,
                    cache,
                    frame,
                    logits,
                    candidates,
                    state,
                    previous_candidates,
                    shuffle_right_edge=mode == "shuffled",
                    path_mixture=path_mixture,
                )
                geometry_valid[0] &= temporal_valid
            ground_truth = cache["ground_truth"][frame].float()
            valid = cache["valid"][frame].bool() & geometry_valid[0]
            for threshold in thresholds:
                prediction, used = decision(
                    fused, candidates, threshold
                )
                error = (prediction - ground_truth).abs()[valid].cpu()
                collected[threshold]["error"].append(error)
                collected[threshold]["bad2"].append(
                    (error > 2).float()
                )
                collected[threshold]["coverage"].append(
                    used[valid].float().cpu()
                )
                clip_errors[threshold].append(error)
            previous_emission = logits
            previous_recursive = fused
            previous_candidates = candidates
        per_clip[clip] = {
            str(threshold): float(
                torch.cat(clip_errors[threshold]).mean()
            )
            for threshold in thresholds
        }
    result = {"thresholds": {}, "per_clip_epe": per_clip}
    for threshold, values in collected.items():
        error = torch.cat(values["error"])
        result["thresholds"][str(threshold)] = {
            "epe": float(error.mean()),
            "bad2": float(torch.cat(values["bad2"]).mean() * 100),
            "coverage": float(
                torch.cat(values["coverage"]).mean() * 100
            ),
        }
    return result


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_caches = load_caches(
        args.train_cache_dir, args.train_clips, "cuda"
    )
    eval_caches = load_caches(
        args.eval_cache_dir, args.eval_clips, "cuda"
    )
    feature_dim = next(iter(train_caches.values()))["left_feature"].shape[1]
    selector = PathEvidenceNet(
        feature_dim, args.descriptor_dim
    ).cuda()
    selector.load_state_dict(
        torch.load(
            args.selector_checkpoint,
            map_location="cuda",
            weights_only=True,
        )
    )
    selector.candidate_count = args.candidates
    selector.eval()
    selector.requires_grad_(False)
    path_net = TemporalPathNet().cuda()
    if args.path_checkpoint is not None:
        path_net.load_state_dict(
            torch.load(
                args.path_checkpoint,
                map_location="cuda",
                weights_only=True,
            )
        )
    optimizer = torch.optim.AdamW(
        path_net.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    losses = []
    for step in range(1, args.steps + 1):
        path_net.train()
        cache = random.choice(list(train_caches.values()))
        frame = random.randrange(1, cache["center"].shape[0])
        previous_logits, previous_candidates, _ = emission(
            selector, cache, frame - 1, args.candidates
        )
        if args.teacher_forcing_probability > 0:
            previous_target = soft_improvement_target(
                previous_candidates,
                cache["ground_truth"][frame - 1].float(),
            )
            previous_probability = (
                (1 - args.teacher_forcing_probability)
                * previous_logits.softmax(dim=0)
                + args.teacher_forcing_probability * previous_target
            )
            previous_logits = previous_probability.clamp_min(1e-8).log()
        current_logits, current_candidates, current_valid = emission(
            selector, cache, frame, args.candidates
        )
        fused, temporal_valid = add_temporal_path(
            selector,
            path_net,
            cache,
            frame,
            current_logits,
            current_candidates,
            previous_logits,
            previous_candidates,
            path_mixture=args.path_mixture,
        )
        ground_truth = cache["ground_truth"][frame].float()
        valid = (
            cache["valid"][frame].bool()
            & current_valid.all(dim=0)
            & temporal_valid
        )
        target = soft_improvement_target(
            current_candidates, ground_truth
        )
        valid_indices = valid.flatten().nonzero()[:, 0]
        if valid_indices.numel() > args.pixels_per_step:
            order = torch.randperm(
                valid_indices.numel(), device="cuda"
            )[: args.pixels_per_step]
            valid_indices = valid_indices[order]
        log_probability = fused.flatten(1)[
            :, valid_indices
        ].log_softmax(dim=0)
        selected_target = target.flatten(1)[:, valid_indices]
        classification_loss = -(
            selected_target * log_probability
        ).sum(dim=0).mean()
        candidate_error = (
            current_candidates - ground_truth[None]
        ).abs().flatten(1)[:, valid_indices]
        expected_error = (
            log_probability.exp() * candidate_error
        ).sum(dim=0).mean() / cache["offsets"].abs().max().clamp_min(1)
        loss = classification_loss + args.regret_weight * expected_error
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss))
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(f"step={step:04d} loss={losses[-1]:.6f}")

    thresholds = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
    results = {
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "loss": {
            "initial_20_mean": (
                float(np.mean(losses[:20])) if losses else None
            ),
            "final_20_mean": (
                float(np.mean(losses[-20:])) if losses else None
            ),
        },
        "eval": {},
    }
    for mode in ("per_frame", "one_step", "recursive", "shuffled"):
        results["eval"][mode] = evaluate_mode(
            selector,
            path_net,
            eval_caches,
            mode,
            thresholds,
            args.path_mixture,
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(path_net.state_dict(), args.output_dir / "path_model.pth")
    with (args.output_dir / "results.json").open("w") as handle:
        json.dump(results, handle, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
