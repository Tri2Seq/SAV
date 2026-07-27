"""Train the per-frame evidence model used by the Quad-PATH sanity test."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PathEvidenceNet(nn.Module):
    def __init__(self, feature_dim: int, descriptor_dim: int = 16) -> None:
        super().__init__()
        self.project = nn.Conv2d(
            feature_dim, descriptor_dim, kernel_size=1, bias=False
        )
        self.score = nn.Sequential(
            nn.Linear(2 * descriptor_dim + 6, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        cache: dict,
        frame: int,
        candidate_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        left = cache["left_feature"][frame : frame + 1].float()
        right = cache["right_feature"][frame : frame + 1].float()
        center = cache["center"][frame].float()
        stereo_score = cache["stereo_score"][frame].float()
        offsets = cache["offsets"].float()
        height, width = center.shape
        candidates = center[None] + offsets[candidate_indices]
        selected_score = torch.gather(stereo_score, 0, candidate_indices)

        projected_left = F.normalize(self.project(left), dim=1)
        projected_right = F.normalize(self.project(right), dim=1)
        yy, xx = torch.meshgrid(
            torch.arange(height, device=center.device),
            torch.arange(width, device=center.device),
            indexing="ij",
        )
        disparity = candidates * (width / float(cache["full_width"]))
        sample_x = xx[None].float() - disparity
        sample_y = yy[None].float().expand_as(sample_x)
        grid = torch.stack(
            (
                2 * sample_x / max(width - 1, 1) - 1,
                2 * sample_y / max(height - 1, 1) - 1,
            ),
            dim=-1,
        )
        sampled_right = F.grid_sample(
            projected_right.expand(candidate_indices.shape[0], -1, -1, -1),
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )
        left_descriptor = projected_left.expand_as(sampled_right)
        descriptor_product = left_descriptor * sampled_right
        descriptor_difference = (left_descriptor - sampled_right).abs()

        anchor_score = selected_score[0:1]
        score_mean = selected_score.mean(dim=0, keepdim=True)
        score_std = selected_score.std(dim=0, keepdim=True).clamp_min(1e-4)
        offset = offsets[candidate_indices] / offsets.abs().max().clamp_min(1)
        anchor_flag = torch.zeros_like(candidates)
        anchor_flag[0] = 1
        geometry_valid = (
            (sample_x >= 0) & (sample_x <= width - 1)
        ).float()
        scalar_evidence = torch.stack(
            (
                (selected_score - score_mean) / score_std,
                selected_score - anchor_score,
                offset,
                offset.abs(),
                anchor_flag,
                geometry_valid,
            ),
            dim=1,
        )
        evidence = torch.cat(
            (
                descriptor_product.permute(0, 2, 3, 1),
                descriptor_difference.permute(0, 2, 3, 1),
                scalar_evidence.permute(0, 2, 3, 1),
            ),
            dim=-1,
        )
        logits = self.score(evidence).squeeze(-1)
        logits = logits.masked_fill(geometry_valid == 0, -1e4)
        return logits, candidates, geometry_valid.bool()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_cache_dir", type=Path, required=True)
    parser.add_argument("--train_clips", nargs="+", required=True)
    parser.add_argument("--eval_cache_dir", type=Path, required=True)
    parser.add_argument("--eval_clips", nargs="+", required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--pixels_per_step", type=int, default=4096)
    parser.add_argument("--candidates", type=int, default=16)
    parser.add_argument("--descriptor_dim", type=int, default=16)
    parser.add_argument("--regret_weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def load_caches(directory: Path, clips: list[str], device: str) -> dict:
    caches = {}
    for clip in clips:
        cache = torch.load(
            directory / f"{clip}.pt",
            map_location=device,
            weights_only=False,
        )
        caches[clip] = cache
    return caches


def candidate_indices(cache: dict, frame: int, count: int) -> torch.Tensor:
    offsets = cache["offsets"]
    anchor = int(torch.argmin(offsets.abs()).item())
    score = cache["stereo_score"][frame].float().clone()
    score[anchor] = -torch.inf
    alternatives = score.topk(
        min(count - 1, score.shape[0] - 1), dim=0
    ).indices
    return torch.cat(
        (
            torch.full_like(alternatives[:1], anchor),
            alternatives,
        ),
        dim=0,
    )


def soft_improvement_target(
    candidates: torch.Tensor,
    ground_truth: torch.Tensor,
    margin: float = 0.5,
    temperature: float = 0.5,
) -> torch.Tensor:
    error = (candidates - ground_truth[None]).abs()
    improving = error[1:] + margin < error[0:1]
    target = torch.zeros_like(error)
    any_improving = improving.any(dim=0)
    target[0] = ~any_improving
    alternative_weight = torch.exp(-error[1:] / temperature) * improving
    alternative_weight = alternative_weight / alternative_weight.sum(
        dim=0, keepdim=True
    ).clamp_min(1e-8)
    target[1:] = alternative_weight
    return target


def metric_values(
    prediction: torch.Tensor,
    ground_truth: torch.Tensor,
    valid: torch.Tensor,
) -> dict[str, float]:
    error = (prediction - ground_truth).abs()[valid]
    return {
        "epe": float(error.mean()),
        "bad2": float((error > 2).float().mean() * 100),
        "pixels": int(error.numel()),
    }


@torch.inference_mode()
def evaluate(
    model: PathEvidenceNet,
    caches: dict,
    thresholds: list[float],
) -> dict:
    model.eval()
    accumulator = {
        threshold: {"error": [], "bad2": [], "coverage": []}
        for threshold in thresholds
    }
    anchor_error = []
    anchor_bad2 = []
    stereo_error = []
    stereo_bad2 = []

    for cache in caches.values():
        frames = cache["center"].shape[0]
        for frame in range(frames):
            indices = candidate_indices(
                cache, frame, model.candidate_count
            )
            logits, candidates, geometry_valid = model(
                cache, frame, indices
            )
            ground_truth = cache["ground_truth"][frame].float()
            valid = cache["valid"][frame].bool() & geometry_valid[0]
            anchor = candidates[0]
            stereo = candidates[
                cache["stereo_score"][frame]
                .gather(0, indices)
                .argmax(dim=0),
                torch.arange(candidates.shape[1], device=anchor.device)[:, None],
                torch.arange(candidates.shape[2], device=anchor.device)[None, :],
            ]
            anchor_metric = metric_values(anchor, ground_truth, valid)
            stereo_metric = metric_values(stereo, ground_truth, valid)
            anchor_error.extend(
                [anchor_metric["epe"]] * anchor_metric["pixels"]
            )
            anchor_bad2.extend(
                [anchor_metric["bad2"] / 100] * anchor_metric["pixels"]
            )
            stereo_error.extend(
                [stereo_metric["epe"]] * stereo_metric["pixels"]
            )
            stereo_bad2.extend(
                [stereo_metric["bad2"] / 100] * stereo_metric["pixels"]
            )

            best_alternative = logits[1:].argmax(dim=0) + 1
            rows = torch.arange(candidates.shape[1], device=anchor.device)[:, None]
            columns = torch.arange(
                candidates.shape[2], device=anchor.device
            )[None, :]
            alternative = candidates[best_alternative, rows, columns]
            log_odds = (
                logits[best_alternative, rows, columns] - logits[0]
            )
            for threshold in thresholds:
                use_alternative = (log_odds > threshold) & valid
                prediction = torch.where(
                    use_alternative, alternative, anchor
                )
                error = (prediction - ground_truth).abs()[valid]
                accumulator[threshold]["error"].append(error.cpu())
                accumulator[threshold]["bad2"].append(
                    (error > 2).float().cpu()
                )
                accumulator[threshold]["coverage"].append(
                    use_alternative[valid].float().cpu()
                )

    results = {
        "anchor": {
            "epe": float(np.average(anchor_error)),
            "bad2": float(np.average(anchor_bad2) * 100),
        },
        "stereo_top1": {
            "epe": float(np.average(stereo_error)),
            "bad2": float(np.average(stereo_bad2) * 100),
        },
        "thresholds": {},
    }
    for threshold, values in accumulator.items():
        error = torch.cat(values["error"])
        bad2 = torch.cat(values["bad2"])
        coverage = torch.cat(values["coverage"])
        results["thresholds"][str(threshold)] = {
            "epe": float(error.mean()),
            "bad2": float(bad2.mean() * 100),
            "coverage": float(coverage.mean() * 100),
        }
    return results


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda"
    train_caches = load_caches(
        args.train_cache_dir, args.train_clips, device
    )
    eval_caches = load_caches(
        args.eval_cache_dir, args.eval_clips, device
    )
    feature_dim = next(iter(train_caches.values()))["left_feature"].shape[1]
    model = PathEvidenceNet(feature_dim, args.descriptor_dim).cuda()
    model.candidate_count = args.candidates
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    losses = []

    for step in range(1, args.steps + 1):
        model.train()
        cache = random.choice(list(train_caches.values()))
        frame = random.randrange(cache["center"].shape[0])
        indices = candidate_indices(cache, frame, args.candidates)
        logits, candidates, geometry_valid = model(cache, frame, indices)
        ground_truth = cache["ground_truth"][frame].float()
        valid = cache["valid"][frame].bool() & geometry_valid.all(dim=0)
        target = soft_improvement_target(candidates, ground_truth)
        valid_indices = valid.flatten().nonzero()[:, 0]
        if valid_indices.numel() > args.pixels_per_step:
            order = torch.randperm(
                valid_indices.numel(), device=device
            )[: args.pixels_per_step]
            valid_indices = valid_indices[order]
        log_probability = logits.flatten(1)[:, valid_indices].log_softmax(
            dim=0
        )
        selected_target = target.flatten(1)[:, valid_indices]
        classification_loss = -(
            selected_target * log_probability
        ).sum(dim=0).mean()
        candidate_error = (
            candidates - ground_truth[None]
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
    train_results = evaluate(model, train_caches, thresholds)
    eval_results = evaluate(model, eval_caches, thresholds)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output_dir / "model.pth")
    result = {
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "loss": {
            "initial_20_mean": float(np.mean(losses[:20])),
            "final_20_mean": float(np.mean(losses[-20:])),
            "reduction_percent": float(
                100 * (1 - np.mean(losses[-20:]) / np.mean(losses[:20]))
            ),
        },
        "train": train_results,
        "eval": eval_results,
    }
    with (args.output_dir / "results.json").open("w") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
