"""Train the restricted Reversible Geometry Commitment (RGC) pilot.

The frozen state contains one PPMStereo anchor and three epipolar
counterfactuals.  This file deliberately exposes only scalar observation and
stereo-transport terms: there is no dense feature, residual head, or soft
disparity blend that could hide a generic temporal post-processor.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--train_manifest", type=Path, required=True)
    parser.add_argument("--val_manifest", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=("node", "forward", "bidirectional", "shuffled"),
        default="bidirectional",
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--learning_rate", type=float, default=0.03)
    parser.add_argument("--label_margin", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def clip_from_line(line: str) -> str:
    match = re.fullmatch(r"train/dataset([1-7])/keyframe(\d+)", line.strip())
    if match is None:
        raise ValueError(f"invalid or forbidden manifest entry: {line!r}")
    return f"d{match.group(1)}k{match.group(2)}"


def read_manifest(path: Path) -> list[str]:
    clips = [clip_from_line(line) for line in path.read_text().splitlines() if line]
    if not clips:
        raise ValueError(f"empty manifest: {path}")
    return clips


def inverse_softplus(value: float) -> float:
    return math.log(math.expm1(value))


class RGC(nn.Module):
    """Five shared scalars plus exact K-state temporal message passing."""

    def __init__(self) -> None:
        super().__init__()
        self.raw_energy_scale = nn.Parameter(torch.tensor(inverse_softplus(4.0)))
        self.raw_anchor_bias = nn.Parameter(torch.tensor(inverse_softplus(3.0)))
        self.raw_distance_penalty = nn.Parameter(torch.tensor(inverse_softplus(0.2)))
        self.raw_geometry_strength = nn.Parameter(torch.tensor(inverse_softplus(1.0)))
        self.raw_match_reward = nn.Parameter(torch.tensor(inverse_softplus(0.5)))

    def positive_parameters(self) -> dict[str, torch.Tensor]:
        return {
            "energy_scale": F.softplus(self.raw_energy_scale),
            "anchor_bias": F.softplus(self.raw_anchor_bias),
            "distance_penalty": F.softplus(self.raw_distance_penalty),
            "geometry_strength": F.softplus(self.raw_geometry_strength),
            "match_reward": F.softplus(self.raw_match_reward),
        }

    def unary(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        p = self.positive_parameters()
        candidates = batch["candidates_native_px"]
        anchor = candidates[:, :1]
        distance = torch.log1p((candidates - anchor).abs() / 8.0)
        anchor_indicator = torch.zeros_like(candidates)
        anchor_indicator[:, 0] = 1.0
        score = (
            p["energy_scale"] * batch["observation_energy"]
            + p["anchor_bias"] * anchor_indicator
            - p["distance_penalty"] * distance
        )
        return score.masked_fill(~batch["candidate_valid"], -1e4)

    @staticmethod
    def warp(value: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor,
             mode: str = "bilinear") -> torch.Tensor:
        """Sample a KxHxW target tensor at source coordinates plus (dx, dy)."""
        _, height, width = value.shape
        yy, xx = torch.meshgrid(
            torch.arange(height, device=value.device),
            torch.arange(width, device=value.device), indexing="ij"
        )
        grid = torch.stack(
            (
                2.0 * (xx + dx) / max(width - 1, 1) - 1.0,
                2.0 * (yy + dy) / max(height - 1, 1) - 1.0,
            ),
            dim=-1,
        )
        return F.grid_sample(
            value[None], grid[None], mode=mode, padding_mode="zeros",
            align_corners=True,
        )[0]

    def transition(
        self,
        source_candidates: torch.Tensor,
        source_valid: torch.Tensor,
        target_candidates: torch.Tensor,
        target_valid: torch.Tensor,
        transported_source: torch.Tensor,
        transport_valid: torch.Tensor,
        left_score: torch.Tensor,
        right_score: torch.Tensor,
    ) -> torch.Tensor:
        """Return K_source x K_target stereo-transport log potentials."""
        p = self.positive_parameters()
        residual = transported_source[:, None] - target_candidates[None]
        reliability = (
            ((left_score.clamp(-1, 1) + 1.0) / 2.0)[None]
            * ((right_score.clamp(-1, 1) + 1.0) / 2.0)[:, None]
        )
        score = reliability * (
            p["match_reward"]
            - p["geometry_strength"] * torch.log1p((residual / 8.0).square())
        )
        valid = (
            source_valid[:, None]
            & target_valid[None]
            & transport_valid[:, None]
        )
        return torch.where(valid, score, torch.zeros_like(score))

    def reverse_transition(
        self,
        previous_candidates: torch.Tensor,
        previous_valid: torch.Tensor,
        current_candidates: torch.Tensor,
        current_valid: torch.Tensor,
        current_transported_to_previous: torch.Tensor,
        transport_valid: torch.Tensor,
        left_score: torch.Tensor,
        right_score: torch.Tensor,
    ) -> torch.Tensor:
        """Return K_previous x K_current potentials for backward transports."""
        p = self.positive_parameters()
        residual = (
            previous_candidates[:, None]
            - current_transported_to_previous[None]
        )
        reliability = (
            ((left_score.clamp(-1, 1) + 1.0) / 2.0)[None, None]
            * ((right_score.clamp(-1, 1) + 1.0) / 2.0)[None]
        )
        score = reliability * (
            p["match_reward"]
            - p["geometry_strength"] * torch.log1p((residual / 8.0).square())
        )
        valid = (
            previous_valid[:, None]
            & current_valid[None]
            & transport_valid[None]
        )
        return torch.where(valid, score, torch.zeros_like(score))

    @staticmethod
    def edge_index(index: int, edge_count: int, shuffled: bool) -> int:
        return (index + max(edge_count // 2, 1)) % edge_count if shuffled else index

    def forward_messages(
        self, batch: dict[str, torch.Tensor], unary: torch.Tensor,
        shuffled: bool,
    ) -> torch.Tensor:
        frames = unary.shape[0]
        alpha = [unary[0]]
        for time in range(1, frames):
            edge = self.edge_index(time - 1, frames - 1, shuffled)
            dx = batch["backward_left_dx_cells"][edge]
            dy = batch["backward_left_dy_cells"][edge]
            previous_alpha = self.warp(alpha[-1], dx, dy)
            previous_candidates = self.warp(
                batch["candidates_native_px"][time - 1], dx, dy
            )
            previous_valid = self.warp(
                batch["candidate_valid"][time - 1].float(), dx, dy, "nearest"
            ) > 0.5
            pair = self.reverse_transition(
                previous_candidates,
                previous_valid,
                batch["candidates_native_px"][time],
                batch["candidate_valid"][time],
                batch["backward_transported_candidate_native_px"][edge],
                batch["backward_transport_valid"][edge],
                batch["backward_left_match_score"][edge],
                batch["backward_right_match_score"][edge],
            )
            current = unary[time] + torch.logsumexp(
                previous_alpha[:, None] + pair, dim=0
            )
            alpha.append(current - torch.logsumexp(current, dim=0, keepdim=True))
        return torch.stack(alpha)

    def backward_messages(
        self, batch: dict[str, torch.Tensor], unary: torch.Tensor,
        shuffled: bool,
    ) -> torch.Tensor:
        frames = unary.shape[0]
        beta = [torch.zeros_like(unary[0]) for _ in range(frames)]
        for time in range(frames - 2, -1, -1):
            edge = self.edge_index(time, frames - 1, shuffled)
            dx = batch["left_dx_cells"][edge]
            dy = batch["left_dy_cells"][edge]
            next_score = self.warp(unary[time + 1] + beta[time + 1], dx, dy)
            next_candidates = self.warp(
                batch["candidates_native_px"][time + 1], dx, dy
            )
            next_valid = self.warp(
                batch["candidate_valid"][time + 1].float(), dx, dy, "nearest"
            ) > 0.5
            pair = self.transition(
                batch["candidates_native_px"][time],
                batch["candidate_valid"][time],
                next_candidates,
                next_valid,
                batch["transported_candidate_native_px"][edge],
                batch["transport_valid"][edge],
                batch["left_match_score"][edge],
                batch["right_match_score"][edge],
            )
            current = torch.logsumexp(pair + next_score[None], dim=1)
            beta[time] = current - torch.logsumexp(current, dim=0, keepdim=True)
        return torch.stack(beta)

    def forward(self, batch: dict[str, torch.Tensor], mode: str) -> torch.Tensor:
        unary = self.unary(batch)
        if mode == "node":
            return unary
        shuffled = mode == "shuffled"
        alpha = self.forward_messages(batch, unary, shuffled)
        if mode == "forward":
            return alpha
        return alpha + self.backward_messages(batch, unary, shuffled)


TENSOR_KEYS = (
    "candidates_native_px", "candidate_valid", "observation_energy",
    "target_native_px", "target_valid", "transported_candidate_native_px",
    "transport_valid", "left_match_score", "right_match_score",
    "left_dx_cells", "left_dy_cells",
    "backward_transported_candidate_native_px", "backward_transport_valid",
    "backward_left_match_score", "backward_right_match_score",
    "backward_left_dx_cells", "backward_left_dy_cells",
)

_CPU_CACHE: dict[Path, dict[str, torch.Tensor]] = {}


def load_clip(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    if path not in _CPU_CACHE:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if int(payload["clip"][1]) > 7:
            raise ValueError(f"test dataset access is forbidden: {payload['clip']}")
        missing = [key for key in TENSOR_KEYS if key not in payload]
        if missing:
            raise ValueError(f"incomplete RGC cache {path}: missing {missing}")
        _CPU_CACHE[path] = {key: payload[key] for key in TENSOR_KEYS}
    return {
        key: value.to(device=device, dtype=torch.float32)
        if value.dtype.is_floating_point else value.to(device)
        for key, value in _CPU_CACHE[path].items()
    }


def labels_and_weights(
    batch: dict[str, torch.Tensor], margin: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    candidates = batch["candidates_native_px"]
    target = batch["target_native_px"]
    errors = (candidates - target[:, None]).abs()
    errors = errors.masked_fill(~batch["candidate_valid"], float("inf"))
    alternative_error, alternative_index = errors[:, 1:].min(dim=1)
    improvement = errors[:, 0] - alternative_error
    switch = (improvement >= margin) & batch["target_valid"]
    labels = torch.where(switch, alternative_index + 1, 0)
    valid = batch["target_valid"] & batch["candidate_valid"][:, 0]
    positive = (switch & valid).sum().clamp_min(1)
    negative = ((~switch) & valid).sum().clamp_min(1)
    switch_weight = torch.sqrt(negative.float() / positive.float()).clamp(1, 20)
    weights = torch.where(switch, switch_weight, 1.0) * valid
    return labels, weights, valid


def loss_for_clip(
    model: RGC, batch: dict[str, torch.Tensor], mode: str, margin: float
) -> torch.Tensor:
    logits = model(batch, mode)
    labels, weights, _ = labels_and_weights(batch, margin)
    loss = F.cross_entropy(
        logits.permute(0, 2, 3, 1).reshape(-1, logits.shape[1]),
        labels.reshape(-1), reduction="none",
    ).reshape_as(labels)
    return (loss * weights).sum() / weights.sum().clamp_min(1)


@torch.inference_mode()
def metrics_for_clip(
    model: RGC, batch: dict[str, torch.Tensor], mode: str, margin: float
) -> dict[str, float]:
    logits = model(batch, mode)
    node_logits = model(batch, "node")
    selected = logits.argmax(dim=1)
    node_selected = node_logits.argmax(dim=1)
    candidates = batch["candidates_native_px"]
    prediction = candidates.gather(1, selected[:, None])[:, 0]
    anchor = candidates[:, 0]
    target = batch["target_native_px"]
    valid = batch["target_valid"] & batch["candidate_valid"][:, 0]
    error = (prediction - target).abs()[valid]
    anchor_error = (anchor - target).abs()[valid]
    switch = (selected != 0) & valid
    beneficial = switch & ((prediction - target).abs() < (anchor - target).abs())
    harmful = switch & ((prediction - target).abs() > (anchor - target).abs())
    labels, _, _ = labels_and_weights(batch, margin)
    node_margin = node_logits[:, 0] - node_logits[:, 1:].max(dim=1).values
    full_margin = logits[:, 0] - logits[:, 1:].max(dim=1).values
    certificate = (
        ((anchor - target).abs() > 2.0)
        & (labels != 0)
        & (node_margin > 0)
        & (full_margin < 0)
        & (selected == labels)
        & valid
    )
    return {
        "pixels": float(valid.sum()),
        "anchor_epe_sum": float(anchor_error.sum()),
        "epe_sum": float(error.sum()),
        "anchor_bad2_sum": float((anchor_error > 2).sum()),
        "bad2_sum": float((error > 2).sum()),
        "switch_sum": float(switch.sum()),
        "beneficial_sum": float(beneficial.sum()),
        "harmful_sum": float(harmful.sum()),
        "certificate_sum": float(certificate.sum()),
        "node_switch_sum": float(((node_selected != 0) & valid).sum()),
    }


def evaluate(
    model: RGC, cache_dir: Path, clips: list[str], device: torch.device,
    mode: str, margin: float,
) -> dict[str, float]:
    total: dict[str, float] = {}
    for clip in clips:
        result = metrics_for_clip(
            model, load_clip(cache_dir / f"{clip}.pt", device), mode, margin
        )
        for key, value in result.items():
            total[key] = total.get(key, 0.0) + value
    pixels = total["pixels"]
    return {
        "anchor_epe": total["anchor_epe_sum"] / pixels,
        "epe": total["epe_sum"] / pixels,
        "anchor_bad2": 100.0 * total["anchor_bad2_sum"] / pixels,
        "bad2": 100.0 * total["bad2_sum"] / pixels,
        "switch_percent": 100.0 * total["switch_sum"] / pixels,
        "beneficial_percent": 100.0 * total["beneficial_sum"] / pixels,
        "harmful_percent": 100.0 * total["harmful_sum"] / pixels,
        "certificate_percent": 100.0 * total["certificate_sum"] / pixels,
        "node_switch_percent": 100.0 * total["node_switch_sum"] / pixels,
    }


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    train_clips = read_manifest(args.train_manifest)
    val_clips = read_manifest(args.val_manifest)
    if set(train_clips) & set(val_clips):
        raise ValueError("train and validation manifests overlap")
    missing = [clip for clip in train_clips + val_clips
               if not (args.cache_dir / f"{clip}.pt").is_file()]
    if missing:
        raise FileNotFoundError(f"missing caches: {missing}")

    model = RGC().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_epe = float("inf")
    history = []
    for epoch in range(args.epochs):
        model.train()
        order = train_clips.copy()
        random.shuffle(order)
        losses = []
        for clip in order:
            batch = load_clip(args.cache_dir / f"{clip}.pt", device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for_clip(model, batch, args.mode, args.label_margin)
            loss.backward()
            optimizer.step()
            losses.append(float(loss))
        if epoch == 0 or (epoch + 1) % 5 == 0:
            model.eval()
            validation = evaluate(
                model, args.cache_dir, val_clips, device, args.mode,
                args.label_margin,
            )
            record = {
                "epoch": epoch + 1,
                "loss": sum(losses) / len(losses),
                "validation": validation,
                "parameters": {
                    key: float(value) for key, value in
                    model.positive_parameters().items()
                },
            }
            history.append(record)
            print(json.dumps(record), flush=True)
            if validation["epe"] < best_epe:
                best_epe = validation["epe"]
                torch.save(model.state_dict(), args.output_dir / "best.pt")

    model.load_state_dict(
        torch.load(args.output_dir / "best.pt", map_location=device,
                   weights_only=True)
    )
    model.eval()
    controls = {
        mode: evaluate(
            model, args.cache_dir, val_clips, device, mode, args.label_margin
        )
        for mode in ("node", "forward", "bidirectional", "shuffled")
    }
    summary = {
        "seed": args.seed,
        "trained_mode": args.mode,
        "train_clips": train_clips,
        "val_clips": val_clips,
        "best_validation_epe": best_epe,
        "controls": controls,
        "parameters": {
            key: float(value) for key, value in model.positive_parameters().items()
        },
        "history": history,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"final": summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
