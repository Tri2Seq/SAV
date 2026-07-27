"""Pre-training statistics gate for surface-coupled radiance environments."""

from __future__ import annotations

import argparse
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from stereoanyvideo.datasets.video_datasets import fetch_dataloader
from stereoanyvideo.models.core.surface_radiance import surface_coupled_radiance
from stereoanyvideo.train_scared_adaptation import (
    apply_temporal_radiometric_field,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sceneflow_root", type=Path, required=True)
    parser.add_argument("--sceneflow_index", type=Path, required=True)
    parser.add_argument("--target", type=Path, default=Path("results/lr_photometric_raw.npz"))
    parser.add_argument(
        "--target_summary",
        type=Path,
        default=Path("results/lr_photometric.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=12)
    parser.add_argument("--sample_len", type=int, default=5)
    parser.add_argument("--crop_size", type=int, nargs=2, default=[128, 256])
    parser.add_argument(
        "--strengths",
        type=float,
        nargs="+",
        default=[0.05, 0.1, 0.15, 0.2, 0.25],
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--control_strength", type=float, default=0.3)
    parser.add_argument("--include_ablations", action="store_true")
    return parser.parse_args()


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


def correspondence_logratio(
    images: torch.Tensor,
    disparity: torch.Tensor,
    extra_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    weights = images.new_tensor([0.299, 0.587, 0.114]).view(1, 1, 1, 3, 1, 1)
    luminance = (images * weights).sum(dim=3) / 255.0
    left = luminance[:, :, 0]
    right = luminance[:, :, 1].flatten(0, 1).unsqueeze(1)
    batch, frames, height, width = left.shape
    x = torch.arange(width, device=images.device).view(1, 1, width)
    y = torch.arange(height, device=images.device).view(1, height, 1)
    sample_x = x - disparity.flatten(0, 1)
    grid_x = 2.0 * sample_x / (width - 1) - 1.0
    grid_y = 2.0 * y.expand_as(sample_x) / (height - 1) - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1)
    warped = F.grid_sample(
        right,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )[:, 0].unflatten(0, (batch, frames))
    valid = torch.isfinite(disparity) & (disparity > 0)
    valid &= (sample_x.unflatten(0, (batch, frames)) >= 0)
    valid &= left > 0.02
    valid &= warped > 0.02
    if extra_mask is not None:
        valid &= extra_mask.bool()
    logratio = (
        torch.log(left.clamp_min(1e-4))
        - torch.log(warped.clamp_min(1e-4))
    )
    values = []
    residuals = []
    for batch_index in range(batch):
        for frame_index in range(frames):
            frame_values = logratio[batch_index, frame_index][
                valid[batch_index, frame_index]
            ]
            if frame_values.numel() == 0:
                continue
            values.append(frame_values)
            residuals.append(frame_values - frame_values.mean())
    return torch.cat(values), torch.cat(residuals)


def summarize(
    values: list[np.ndarray],
    residuals: list[np.ndarray],
    target_quantiles: np.ndarray,
    target_residual_std: float,
    target_spatial_fraction: float,
) -> dict:
    joined = np.concatenate(values)
    joined_residuals = np.concatenate(residuals)
    absolute = np.abs(joined)
    quantiles = np.quantile(absolute, [0.5, 0.9, 0.99])
    score = float(
        np.mean(
            np.abs(
                np.log((quantiles + 1e-6) / (target_quantiles + 1e-6))
            )
        )
    )
    residual_std = float(joined_residuals.std())
    signed_std = float(joined.std())
    spatial_fraction = residual_std / max(signed_std, 1e-6)
    primary_quantile_error = float(
        np.mean(
            np.abs(
                np.log(
                    (quantiles[:2] + 1e-6)
                    / (target_quantiles[:2] + 1e-6)
                )
            )
        )
    )
    return {
        "pairs": int(joined.size),
        "abs_p50": float(quantiles[0]),
        "abs_p90": float(quantiles[1]),
        "abs_p99": float(quantiles[2]),
        "signed_std": signed_std,
        "residual_std_after_frame_gain": residual_std,
        "spatial_std_fraction": spatial_fraction,
        "target_log_quantile_error": score,
        "target_log_quantile_error_p50_p90": primary_quantile_error,
        "composite_spatial_stat_error": float(
            np.mean(
                [
                    primary_quantile_error,
                    abs(
                        np.log(
                            (residual_std + 1e-6)
                            / (target_residual_std + 1e-6)
                        )
                    ),
                    abs(
                        np.log(
                            (spatial_fraction + 1e-6)
                            / (target_spatial_fraction + 1e-6)
                        )
                    ),
                ]
            )
        ),
    }


def global_right_gain(
    images: torch.Tensor,
    strength: float,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator(device=images.device)
    generator.manual_seed(seed)
    batch, frames = images.shape[:2]
    endpoints = torch.randn(
        batch,
        2,
        generator=generator,
        device=images.device,
        dtype=images.dtype,
    )
    alpha = torch.linspace(
        0,
        1,
        frames,
        device=images.device,
        dtype=images.dtype,
    ).view(1, frames)
    gain = torch.exp(
        strength
        * (
            endpoints[:, :1] * (1 - alpha)
            + endpoints[:, 1:] * alpha
        )
    ).view(batch, frames, 1, 1, 1)
    output = images.clone()
    output[:, :, 1] = (output[:, :, 1] * gain).clamp(0, 255)
    return output


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    target = np.load(args.target)["logratio"].astype(np.float32)
    target_summary = json.loads(args.target_summary.read_text())
    target_quantiles = np.quantile(np.abs(target), [0.5, 0.9, 0.99])
    target_residual_std = float(
        target_summary["resid_std_after_global_gain"]
    )
    target_spatial_fraction = target_residual_std / float(target.std())
    loader = make_loader(args)
    methods = {
        "clean": {"values": [], "residuals": []},
        f"global_{args.control_strength:.3f}": {
            "values": [],
            "residuals": [],
        },
        f"image_plane_{args.control_strength:.3f}": {
            "values": [],
            "residuals": [],
        },
    }
    for strength in args.strengths:
        methods[f"surface_{strength:.3f}"] = {
            "values": [],
            "residuals": [],
        }
        if args.include_ablations:
            for mode in ("shared", "shuffled"):
                methods[f"{mode}_{strength:.3f}"] = {
                    "values": [],
                    "residuals": [],
                }
    support = {name: [] for name in methods}

    iterator = iter(loader)
    for batch_index in range(args.batches):
        batch = next(iterator)
        images = batch["img"].cuda(non_blocking=True)
        disparity = -batch["disp"][:, :, 0, 0].cuda(non_blocking=True)
        clean_values, clean_residuals = correspondence_logratio(
            images,
            disparity,
        )
        methods["clean"]["values"].append(
            clean_values.detach().cpu().numpy()
        )
        methods["clean"]["residuals"].append(
            clean_residuals.detach().cpu().numpy()
        )
        support["clean"].append(1.0)
        control_seed = args.seed * 1000 + batch_index
        global_name = f"global_{args.control_strength:.3f}"
        global_images = global_right_gain(
            images,
            args.control_strength,
            control_seed,
        )
        global_values, global_residuals = correspondence_logratio(
            global_images,
            disparity,
        )
        methods[global_name]["values"].append(
            global_values.detach().cpu().numpy()
        )
        methods[global_name]["residuals"].append(
            global_residuals.detach().cpu().numpy()
        )
        support[global_name].append(
            float(global_values.numel() / clean_values.numel())
        )
        image_plane_name = f"image_plane_{args.control_strength:.3f}"
        torch.manual_seed(control_seed)
        torch.cuda.manual_seed_all(control_seed)
        image_plane_images = apply_temporal_radiometric_field(
            images,
            args.control_strength,
        )
        image_plane_values, image_plane_residuals = correspondence_logratio(
            image_plane_images,
            disparity,
        )
        methods[image_plane_name]["values"].append(
            image_plane_values.detach().cpu().numpy()
        )
        methods[image_plane_name]["residuals"].append(
            image_plane_residuals.detach().cpu().numpy()
        )
        support[image_plane_name].append(
            float(image_plane_values.numel() / clean_values.numel())
        )
        for strength in args.strengths:
            modes = ("full", "shared", "shuffled") if args.include_ablations else ("full",)
            for mode in modes:
                prefix = "surface" if mode == "full" else mode
                name = f"{prefix}_{strength:.3f}"
                rendered, visible = surface_coupled_radiance(
                    images,
                    disparity,
                    strength=strength,
                    seed=args.seed * 1000 + batch_index,
                    mode=mode,
                )
                values, residuals = correspondence_logratio(
                    rendered,
                    disparity,
                    visible,
                )
                methods[name]["values"].append(values.detach().cpu().numpy())
                methods[name]["residuals"].append(
                    residuals.detach().cpu().numpy()
                )
                support[name].append(
                    float(values.numel() / clean_values.numel())
                )
        print(f"processed {batch_index + 1}/{args.batches}", flush=True)

    results = {
        "target": {
            "pairs": int(target.size),
            "abs_p50": float(target_quantiles[0]),
            "abs_p90": float(target_quantiles[1]),
            "abs_p99": float(target_quantiles[2]),
            "signed_std": float(target.std()),
            "residual_std_after_frame_gain": target_residual_std,
            "spatial_std_fraction": target_spatial_fraction,
        },
        "methods": {},
        "config": vars(args),
    }
    for name, method_values in methods.items():
        summary = summarize(
            method_values["values"],
            method_values["residuals"],
            target_quantiles,
            target_residual_std,
            target_spatial_fraction,
        )
        summary["mean_pair_support_vs_clean"] = float(np.mean(support[name]))
        results["methods"][name] = summary
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, indent=2, default=str) + "\n"
    )
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
