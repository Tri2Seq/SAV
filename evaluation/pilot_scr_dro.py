"""One-clip falsification pilot for sampled surface-radiance DRO."""

from __future__ import annotations

import argparse
import json
import random
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from stereoanyvideo.datasets.video_datasets import fetch_dataloader
from stereoanyvideo.models.core.stereoanyvideo import StereoAnyVideo
from stereoanyvideo.models.core.surface_radiance import (
    surface_coupled_radiance,
)
from stereoanyvideo.train_utils.losses import sequence_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--sceneflow_root", type=Path, required=True)
    parser.add_argument("--sceneflow_index", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lambda_scr", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample_len", type=int, default=2)
    parser.add_argument("--crop_size", type=int, nargs=2, default=[128, 256])
    parser.add_argument("--train_iters", type=int, default=2)
    parser.add_argument(
        "--strengths",
        type=float,
        nargs="+",
        default=[0.15, 0.25, 0.50],
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(args: argparse.Namespace):
    loader_args = Namespace(
        image_size=args.crop_size,
        spatial_scale=[0.0, 0.0],
        noyjitter=True,
        saturation_range=[1.0, 1.0],
        img_gamma=None,
        do_flip=False,
        train_datasets=["things"],
        sceneflow_root=str(args.sceneflow_root),
        sceneflow_index=str(args.sceneflow_index),
        sample_len=args.sample_len,
        batch_size=1,
        num_workers=2,
    )
    return fetch_dataloader(loader_args)


def load_model(args: argparse.Namespace) -> StereoAnyVideo:
    model = StereoAnyVideo()
    state = torch.load(args.checkpoint, map_location="cpu")
    if "model" in state:
        state = state["model"]
    if next(iter(state)).startswith("module."):
        state = {
            key.removeprefix("module."): value
            for key, value in state.items()
        }
    model.load_state_dict(state, strict=True)
    model.enable_matching_adapter(rank=8)
    model.requires_grad_(False)
    model.matching_adapter.requires_grad_(True)
    model.cuda().train()
    model.freeze_bn()
    model.depthnet.depthanything.eval()
    return model


def candidate_support(
    images: torch.Tensor,
    feature_disparity: torch.Tensor,
    epsilon: int,
    visibility: torch.Tensor | None,
) -> torch.Tensor:
    batch, frames, _, _, _, _ = images.shape
    height, width = feature_disparity.shape[-2:]
    weights = images.new_tensor([0.299, 0.587, 0.114]).view(
        1, 1, 1, 3, 1, 1
    )
    luminance = (images * weights).sum(dim=3) / 255.0
    luminance = F.interpolate(
        luminance.flatten(0, 2).unsqueeze(1),
        size=(height, width),
        mode="bilinear",
        align_corners=True,
    ).unflatten(0, (batch, frames, 2))[:, :, :, 0]
    left = luminance[:, :, 0]
    right = luminance[:, :, 1].flatten(0, 1).unsqueeze(1)
    x = torch.arange(width, device=images.device).view(1, 1, width)
    y = torch.arange(height, device=images.device).view(1, height, 1)
    anchor = feature_disparity.flatten(0, 1) + epsilon
    support = torch.isfinite(anchor).unflatten(0, (batch, frames))
    support &= feature_disparity > 0
    support &= (left > 0.02) & (left < 0.98)
    for offset in range(-4, 5):
        sample_x = x + offset - anchor
        grid_x = 2.0 * sample_x / (width - 1) - 1.0
        grid_y = 2.0 * y.expand_as(sample_x) / (height - 1) - 1.0
        sampled = F.grid_sample(
            right,
            torch.stack([grid_x, grid_y], dim=-1),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )[:, 0].unflatten(0, (batch, frames))
        in_bounds = (sample_x >= 0) & (sample_x <= width - 1)
        support &= in_bounds.unflatten(0, (batch, frames))
        support &= (sampled > 0.02) & (sampled < 0.98)
    if visibility is not None:
        visible = F.interpolate(
            visibility.float().flatten(0, 1).unsqueeze(1),
            size=(height, width),
            mode="nearest",
        )[:, 0].unflatten(0, (batch, frames))
        support &= visible.bool()
    return support


def geometric_support(
    feature_disparity: torch.Tensor,
    epsilon: int,
) -> torch.Tensor:
    _, _, height, width = feature_disparity.shape
    x = torch.arange(width, device=feature_disparity.device).view(
        1, 1, 1, width
    )
    anchor = feature_disparity + epsilon
    support = torch.isfinite(anchor) & (feature_disparity > 0)
    for offset in range(-4, 5):
        sample_x = x + offset - anchor
        support &= (sample_x >= 0) & (sample_x <= width - 1)
    return support


def candidate_loss(
    evidence: torch.Tensor,
    epsilon: int,
    support: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    positive_index = epsilon + 4
    positive = evidence[:, :, positive_index]
    negatives = torch.cat(
        [
            evidence[:, :, :positive_index],
            evidence[:, :, positive_index + 1 :],
        ],
        dim=2,
    )
    per_pixel = F.softplus(torch.logsumexp(negatives, dim=2) - positive)
    misordered = negatives.max(dim=2).values >= positive
    return per_pixel[support].mean(), misordered[support].float().mean()


def sequence_objective(
    model: StereoAnyVideo,
    images: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    iters: int,
) -> tuple[torch.Tensor, float]:
    predictions = model(
        images[:, :, 0],
        images[:, :, 1],
        iters=iters,
        test_mode=False,
    )
    loss = predictions.new_zeros(())
    epes = []
    for frame_index in range(images.shape[1]):
        frame_loss, metrics = sequence_loss(
            predictions[:, frame_index],
            target[:, frame_index],
            valid[:, frame_index],
        )
        loss = loss + frame_loss / images.shape[1]
        epes.append(metrics["epe"])
    return loss, float(np.mean(epes))


def score_environments(
    model: StereoAnyVideo,
    environments: list[tuple[torch.Tensor, torch.Tensor]],
    disparity: torch.Tensor,
    epsilon: int,
) -> tuple[
    list[torch.Tensor],
    list[torch.Tensor],
    torch.Tensor,
    torch.Tensor,
]:
    evidence = []
    supports = []
    for images, visibility in environments:
        candidate, feature_disparity = model.local_candidate_evidence(
            images[:, :, 0],
            images[:, :, 1],
            disparity,
            epsilon,
        )
        evidence.append(candidate)
        supports.append(
            candidate_support(
                images,
                feature_disparity,
                epsilon,
                visibility,
            )
        )
    common = torch.stack(supports).all(dim=0)
    geometric = geometric_support(feature_disparity, epsilon)
    support_ratio = common.sum() / geometric.sum().clamp_min(1)
    if support_ratio < 0.70:
        raise RuntimeError(
            "common candidate support relative to geometric support is "
            f"{float(support_ratio):.3f}"
        )
    losses = [candidate_loss(item, epsilon, common)[0] for item in evidence]
    return evidence, losses, common, support_ratio


def evaluate(
    model: StereoAnyVideo,
    clean_images: torch.Tensor,
    disparity: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    args: argparse.Namespace,
) -> dict[str, float]:
    environments = []
    for index, strength in enumerate(args.strengths):
        rendered, visible = surface_coupled_radiance(
            clean_images,
            disparity,
            strength=strength,
            seed=10000 + args.seed * 100 + index,
        )
        environments.append((rendered, visible))
    epsilon = 0
    with torch.no_grad():
        evidence, losses, common, support_ratio = score_environments(
            model,
            environments,
            disparity,
            epsilon,
        )
        misorders = [
            candidate_loss(item, epsilon, common)[1]
            for item in evidence
        ]
        _, clean_epe = sequence_objective(
            model, clean_images, target, valid, args.train_iters
        )
        environment_epes = [
            sequence_objective(
                model, images, target, valid, args.train_iters
            )[1]
            for images, _ in environments
        ]
    return {
        "held_candidate_loss_worst": max(float(item) for item in losses),
        "held_candidate_misorder_worst": max(
            float(item) for item in misorders
        ),
        "held_environment_epe_worst": max(environment_epes),
        "clean_epe": clean_epe,
        "common_support_vs_geometric": float(support_ratio),
        "common_support_absolute": float(common.float().mean()),
    }


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(args)
    loader = make_loader(args)
    batch = next(iter(loader))
    clean_images = batch["img"].cuda(non_blocking=True)
    disparity = -batch["disp"][:, :, 0, 0].cuda(non_blocking=True)
    target = -batch["disp"][:, :, 0].cuda(non_blocking=True)
    valid = batch["valid_disp"][:, :, 0].cuda(non_blocking=True)
    parameters = list(model.matching_adapter.parameters())
    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.lr,
        weight_decay=1e-5,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=args.steps,
        pct_start=0.05,
        cycle_momentum=False,
        anneal_strategy="linear",
    )

    initial = evaluate(
        model, clean_images, disparity, target, valid, args
    )
    print(json.dumps({"stage": "initial", **initial}), flush=True)
    for step in range(1, args.steps + 1):
        epsilon = random.randint(-4, 4)
        environments = []
        for index, strength in enumerate(args.strengths):
            environments.append(
                surface_coupled_radiance(
                    clean_images,
                    disparity,
                    strength=strength,
                    seed=args.seed * 100000 + step * 10 + index,
                )
            )
        with torch.no_grad():
            _, selection_losses, _, _ = score_environments(
                model,
                environments,
                disparity,
                epsilon,
            )
            worst_index = int(torch.stack(selection_losses).argmax())
        worst_images, worst_visibility = environments[worst_index]
        optimizer.zero_grad(set_to_none=True)
        clean_loss, clean_epe = sequence_objective(
            model, clean_images, target, valid, args.train_iters
        )
        worst_loss, worst_epe = sequence_objective(
            model, worst_images, target, valid, args.train_iters
        )
        total_loss = clean_loss + worst_loss
        scr_loss = total_loss.new_zeros(())
        if args.lambda_scr > 0:
            evidence, losses, _, _ = score_environments(
                model,
                [(worst_images, worst_visibility)],
                disparity,
                epsilon,
            )
            scr_loss = losses[0]
            total_loss = total_loss + args.lambda_scr * scr_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        if step < args.steps:
            scheduler.step()
        if step == 1 or step % 10 == 0:
            print(
                json.dumps(
                    {
                        "step": step,
                        "loss": float(total_loss.detach()),
                        "scr_loss": float(scr_loss.detach()),
                        "clean_epe": clean_epe,
                        "worst_epe": worst_epe,
                        "worst_environment": worst_index,
                        "lr": optimizer.param_groups[0]["lr"],
                    }
                ),
                flush=True,
            )

    final = evaluate(model, clean_images, disparity, target, valid, args)
    result = {
        "config": vars(args),
        "initial": initial,
        "final": final,
        "trainable_parameters": sum(
            parameter.numel() for parameter in parameters
        ),
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, default=str) + "\n"
    )
    torch.save(
        {"matching_adapter": model.matching_adapter.state_dict()},
        args.output_dir / "adapter.pth",
    )
    print(json.dumps({"stage": "final", **final}), flush=True)


if __name__ == "__main__":
    main()
