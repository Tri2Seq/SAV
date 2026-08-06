"""Low-learning-rate PPMStereo adaptation on valid SCARED source clips."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from train_ppm_residual_geometry import (
    full_validation,
    load_model,
    read_manifest,
    training_window,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ppmstereo_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--train_manifest", type=Path, required=True)
    parser.add_argument("--val_manifest", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--trainable", choices=("fine", "updates", "sst", "fnet"), required=True
    )
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--learning_rate", type=float, default=3e-6)
    parser.add_argument("--train_height", type=int, default=256)
    parser.add_argument("--train_frames", type=int, default=5)
    parser.add_argument("--train_iters", type=int, default=4)
    parser.add_argument("--pps_weight", type=float, default=0.0)
    parser.add_argument("--pps_corr_weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def select_parameters(model: torch.nn.Module, mode: str) -> list[torch.nn.Parameter]:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    prefixes = {
        "fine": ("update_block04", "att.2"),
        "updates": ("update_block04", "update_block08", "update_block16", "att"),
        "sst": (
            "time_embed", "time_attn_blocks", "self_attn_blocks",
            "cross_attn_blocks",
        ),
        "fnet": ("fnet",),
    }[mode]
    selected = []
    for name, parameter in model.named_parameters():
        if any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes):
            parameter.requires_grad_(True)
            selected.append(parameter)
    if not selected:
        raise RuntimeError(f"no parameters selected for {mode}")
    return selected


def disparity_to_pps(
    disparity: torch.Tensor, valid: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert metric-free disparity to normalized near-field shading."""
    frames, height, width = disparity.shape
    y, x = torch.meshgrid(
        torch.linspace(-height / width, height / width, height, device=disparity.device),
        torch.linspace(-1.0, 1.0, width, device=disparity.device),
        indexing="ij",
    )
    rays = torch.stack((x, y, torch.ones_like(x)), dim=-1)
    points = width * rays[None] / disparity.clamp_min(1e-3)[..., None]

    du = points[:, 1:-1, 2:] - points[:, 1:-1, :-2]
    dv = points[:, 2:, 1:-1] - points[:, :-2, 1:-1]
    normal_vectors = torch.cross(dv, du, dim=-1)
    normals = normal_vectors / torch.sqrt(
        normal_vectors.square().sum(dim=-1, keepdim=True) + 1e-6
    )
    centers = points[:, 1:-1, 1:-1]
    light = -centers / torch.sqrt(
        centers.square().sum(dim=-1, keepdim=True) + 1e-6
    )
    log_attenuation = -torch.log(
        centers.square().sum(dim=-1).clamp_min(1e-6)
    )

    support = (
        valid[:, 1:-1, 1:-1]
        & valid[:, 1:-1, 2:]
        & valid[:, 1:-1, :-2]
        & valid[:, 2:, 1:-1]
        & valid[:, :-2, 1:-1]
    )
    flat = log_attenuation.flatten(1)
    flat_support = support.flatten(1)
    minimum = flat.masked_fill(~flat_support, torch.inf).amin(1)[:, None, None]
    maximum = flat.masked_fill(~flat_support, -torch.inf).amax(1)[:, None, None]
    attenuation = (log_attenuation - minimum) / (maximum - minimum).clamp_min(1e-6)
    cosine = (light * normals).sum(dim=-1).clamp(-1.0, 1.0)
    attenuation = torch.nan_to_num(attenuation)
    cosine = torch.nan_to_num(cosine)
    return attenuation * cosine, support


def pps_losses(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    left: torch.Tensor,
    compute_correlation: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    predicted_pps, support = disparity_to_pps(prediction, valid)
    with torch.no_grad():
        target_pps, _ = disparity_to_pps(target, valid)
    gray = (
        left[:, 0] * 0.2989 + left[:, 1] * 0.5870 + left[:, 2] * 0.1140
    )[:, 1:-1, 1:-1] / 255.0
    support = support & (gray < 0.98)
    supervised = F.mse_loss(predicted_pps[support], target_pps[support])

    if not compute_correlation:
        return supervised, prediction.new_zeros(())
    correlations = []
    for frame in range(prediction.shape[0]):
        mask = support[frame]
        image_values = gray[frame][mask]
        pps_values = predicted_pps[frame][mask]
        image_values = image_values - image_values.mean()
        pps_values = pps_values - pps_values.mean()
        correlations.append(
            (image_values * pps_values).sum()
            / (
                torch.sqrt(image_values.square().sum() + 1e-6)
                * torch.sqrt(pps_values.square().sum() + 1e-6)
            )
        )
    correlation = 1.0 - torch.stack(correlations).mean()
    return supervised, correlation


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    train_clips = read_manifest(args.train_manifest)
    val_clips = read_manifest(args.val_manifest)
    if set(train_clips) & set(val_clips):
        raise ValueError("training and validation manifests overlap")

    model = load_model(args)
    parameters = select_parameters(model, args.trainable)
    model.train()
    if hasattr(model, "freeze_bn"):
        model.freeze_bn()
    optimizer = torch.optim.AdamW(
        parameters, lr=args.learning_rate, weight_decay=1e-4
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    for step in range(1, args.steps + 1):
        clip = rng.choice(train_clips)
        left, right, target, valid = training_window(
            args.data_root, clip, args.train_frames, args.train_height, rng
        )
        left, right, target, valid = (
            value.cuda(non_blocking=True) for value in (left, right, target, valid)
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            prediction, _ = model(
                left[None], right[None], iters=args.train_iters, test_mode=True
            )
        prediction = prediction[0, :, 0].abs().float()
        stereo_loss = F.smooth_l1_loss(prediction[valid], target[valid], beta=1.0)
        pps_loss = prediction.new_zeros(())
        pps_corr_loss = prediction.new_zeros(())
        if args.pps_weight or args.pps_corr_weight:
            pps_loss, pps_corr_loss = pps_losses(
                prediction,
                target,
                valid,
                left,
                compute_correlation=bool(args.pps_corr_weight),
            )
        loss = stereo_loss
        if args.pps_weight:
            loss = loss + args.pps_weight * pps_loss
        if args.pps_corr_weight:
            loss = loss + args.pps_corr_weight * pps_corr_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        if step == 1 or step % 10 == 0:
            record = {
                "step": step,
                "clip": clip,
                "loss": float(loss),
                "stereo_loss": float(stereo_loss),
                "pps_loss": float(pps_loss),
                "pps_corr_loss": float(pps_corr_loss),
            }
            history.append(record)
            print(json.dumps(record), flush=True)

    torch.save(model.state_dict(), args.output_dir / "model.pt")
    model.eval()
    validation = full_validation(model, args.data_root, val_clips)
    summary = {
        "seed": args.seed,
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "pps_weight": args.pps_weight,
        "pps_corr_weight": args.pps_corr_weight,
        "trainable": args.trainable,
        "trainable_parameters": sum(parameter.numel() for parameter in parameters),
        "train_clips": train_clips,
        "val_clips": val_clips,
        "validation": validation,
        "history": history,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"final": summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
