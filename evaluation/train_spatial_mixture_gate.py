"""Train a small frozen-branch spatial mixture gate on cached SCARED outputs."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from evaluate_fast_bida_selector import projection


METRICS = ("epe_px", "bad1_pct", "bad2_pct")


class Block(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(inplace=True),
        )


class SpatialMixtureGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = Block(8, 24)
        self.enc2 = Block(24, 48)
        self.bottleneck = Block(48, 96)
        self.dec2 = Block(96 + 48, 48)
        self.dec1 = Block(48 + 24, 24)
        self.output = nn.Conv2d(24, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        first = self.enc1(x)
        second = self.enc2(F.avg_pool2d(first, 2))
        hidden = self.bottleneck(F.avg_pool2d(second, 2))
        hidden = F.interpolate(hidden, size=second.shape[-2:], mode="bilinear", align_corners=False)
        hidden = self.dec2(torch.cat((hidden, second), dim=1))
        hidden = F.interpolate(hidden, size=first.shape[-2:], mode="bilinear", align_corners=False)
        return self.output(self.dec1(torch.cat((hidden, first), dim=1)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("train-fold", "aggregate", "train-target"), required=True)
    parser.add_argument("--data_root", type=Path)
    parser.add_argument("--promoted_root", type=Path)
    parser.add_argument("--expert_root", type=Path)
    parser.add_argument("--target_data_root", type=Path)
    parser.add_argument("--target_promoted_root", type=Path)
    parser.add_argument("--target_expert_root", type=Path)
    parser.add_argument("--held_dataset", type=int)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--crop_height", type=int, default=256)
    parser.add_argument("--crop_width", type=int, default=384)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cache_training_frames", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--fold_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def clip_names(root: Path) -> list[str]:
    return sorted(path.name for path in root.iterdir() if path.is_dir())


def frame_paths(data_root: Path, promoted_root: Path, clips: list[str]) -> list[tuple]:
    rows = []
    for clip in clips:
        if "_" in clip:
            dataset, keyframe = clip.split("_")
        else:
            dataset, keyframe = clip.split("k")
            keyframe = "k" + keyframe
        data = (
            data_root
            / f"dataset_{dataset.removeprefix('d')}"
            / f"keyframe_{keyframe.removeprefix('k')}"
            / "data"
        )
        left = sorted((data / "left_rectified").glob("*.png"))[:20]
        right = sorted((data / "right_rectified").glob("*.png"))[:20]
        gt = sorted((data / "disparity").glob("*.png"))[:20]
        for index in range(min(len(left), len(right), len(gt))):
            rows.append(
                (
                    clip,
                    index,
                    left[index],
                    right[index],
                    gt[index],
                    promoted_root / clip / f"disparity_{index:05d}.npy",
                )
            )
    return rows


def load_gray(
    path: Path, shape: tuple[int, int], device: torch.device
) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    if image.shape != shape:
        image = cv2.resize(image, shape[::-1], interpolation=cv2.INTER_AREA)
    return torch.from_numpy(image).to(device)[None, None]


def gradient_magnitude(disparity: torch.Tensor) -> torch.Tensor:
    dx = F.pad(disparity[..., 1:] - disparity[..., :-1], (0, 1, 0, 0))
    dy = F.pad(disparity[..., 1:, :] - disparity[..., :-1, :], (0, 0, 0, 1))
    return torch.sqrt(dx.square() + dy.square() + 1e-8)


@torch.no_grad()
def build_inputs(
    left_path: Path,
    right_path: Path,
    promoted_path: Path,
    expert_path: Path,
    gt_path: Path,
    device: torch.device,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    promoted = torch.from_numpy(np.load(promoted_path).astype(np.float32)).to(device)[None, None]
    expert = torch.from_numpy(np.load(expert_path).astype(np.float32)).to(device)[None, None]
    shape = promoted.shape[-2:]
    left = load_gray(left_path, shape, device)
    right = load_gray(right_path, shape, device)
    target = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 128.0
    if target.shape != shape:
        native_width = target.shape[1]
        target = cv2.resize(target, shape[::-1], interpolation=cv2.INTER_NEAREST)
        target *= shape[1] / native_width
    target = torch.from_numpy(target).to(device)[None, None]
    promoted_finite = torch.isfinite(promoted)
    expert_finite = torch.isfinite(expert)
    promoted = torch.nan_to_num(promoted)
    expert = torch.nan_to_num(expert)
    width = promoted.shape[-1]
    photo = []
    for disparity in (promoted, expert):
        grid, visible, _ = projection(disparity[0, 0])
        warped = F.grid_sample(
            right, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        photo.append((left - warped).abs() * visible[None, None])
    features = torch.cat(
        (
            promoted / width,
            expert / width,
            (promoted - expert).abs() / width,
            gradient_magnitude(promoted) / width,
            gradient_magnitude(expert) / width,
            left,
            photo[0],
            photo[1],
        ),
        dim=1,
    )
    valid = (
        (target > 0)
        & promoted_finite
        & (promoted > 0)
        & expert_finite
        & (expert > 0)
    )
    return features, promoted, expert, target, valid


def gate_loss(
    logits: torch.Tensor,
    promoted: torch.Tensor,
    expert: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, dict]:
    weight = torch.sigmoid(logits)
    fused = promoted + weight * (expert - promoted)
    error = (fused - target).abs()
    smooth = F.smooth_l1_loss(fused[valid], target[valid])
    oracle = ((expert - target).abs() < (promoted - target).abs()).float()
    bce = F.binary_cross_entropy_with_logits(logits[valid], oracle[valid])
    soft_bad = (
        torch.sigmoid((error[valid] - 1.0) / 0.25).mean()
        + torch.sigmoid((error[valid] - 2.0) / 0.25).mean()
    )
    loss = smooth + 0.1 * bce + 0.1 * soft_bad
    return loss, {
        "loss": float(loss.detach()),
        "smooth_l1": float(smooth.detach()),
        "oracle_bce": float(bce.detach()),
        "soft_bad_sum": float(soft_bad.detach()),
    }


def metric_row(prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> dict:
    error = (prediction[valid] - target[valid]).abs()
    return {
        "epe_px": float(error.mean()),
        "bad1_pct": float((error > 1.0).float().mean() * 100.0),
        "bad2_pct": float((error > 2.0).float().mean() * 100.0),
    }


def mean_rows(rows: list[dict]) -> dict:
    return {key: float(np.mean([row[key] for row in rows])) for key in METRICS}


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    data_root: Path,
    promoted_root: Path,
    expert_root: Path,
    clips: list[str],
    device: torch.device,
) -> dict:
    per_clip = {}
    for clip in clips:
        rows = {"promoted": [], "expert": [], "fusion": []}
        frames = frame_paths(data_root, promoted_root, [clip])
        for _, index, left, right, gt, promoted_path in frames:
            expert_path = expert_root / clip / f"disparity_{index:05d}.npy"
            features, promoted, expert, target, valid = build_inputs(
                left, right, promoted_path, expert_path, gt, device
            )
            weight = torch.sigmoid(model(features))
            fusion = promoted + weight * (expert - promoted)
            rows["promoted"].append(metric_row(promoted, target, valid))
            rows["expert"].append(metric_row(expert, target, valid))
            rows["fusion"].append(metric_row(fusion, target, valid))
        per_clip[clip] = {name: mean_rows(values) for name, values in rows.items()}
        print(f"Evaluated {clip}", flush=True)
    overall = {
        name: mean_rows([row[name] for row in per_clip.values()])
        for name in ("promoted", "expert", "fusion")
    }
    return {"overall": overall, "per_clip": per_clip}


def train_model(
    data_root: Path,
    promoted_root: Path,
    expert_root: Path,
    clips: list[str],
    steps: int,
    crop_height: int,
    crop_width: int,
    seed: int,
    device: torch.device,
    cache_training_frames: bool = False,
    learning_rate: float = 1e-3,
) -> tuple[nn.Module, list[dict]]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = SpatialMixtureGate().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    frames = frame_paths(data_root, promoted_root, clips)
    cached = None
    if cache_training_frames:
        cached = []
        for clip, index, left, right, gt, promoted_path in frames:
            expert_path = expert_root / clip / f"disparity_{index:05d}.npy"
            cached.append(
                tuple(
                    tensor.cpu()
                    for tensor in build_inputs(
                        left, right, promoted_path, expert_path, gt, device
                    )
                )
            )
        print(f"Cached {len(cached)} training frames in memory", flush=True)
    history = []
    model.train()
    for step in range(1, steps + 1):
        frame_index = random.randrange(len(frames))
        clip, index, left, right, gt, promoted_path = frames[frame_index]
        if cached is None:
            expert_path = expert_root / clip / f"disparity_{index:05d}.npy"
            features, promoted, expert, target, valid = build_inputs(
                left, right, promoted_path, expert_path, gt, device
            )
        else:
            features, promoted, expert, target, valid = cached[frame_index]
        height, width = target.shape[-2:]
        top = random.randint(0, height - crop_height)
        left_edge = random.randint(0, width - crop_width)
        crop = (
            slice(None),
            slice(None),
            slice(top, top + crop_height),
            slice(left_edge, left_edge + crop_width),
        )
        features = features[crop].to(device)
        promoted = promoted[crop].to(device)
        expert = expert[crop].to(device)
        target = target[crop].to(device)
        valid = valid[crop].to(device)
        logits = model(features)
        loss, row = gate_loss(
            logits, promoted, expert, target, valid
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == steps:
            row["step"] = step
            history.append(row)
            print(json.dumps(row), flush=True)
    return model.eval(), history


def train_fold(args: argparse.Namespace) -> None:
    device = torch.device(f"cuda:{args.gpu}")
    clips = clip_names(args.promoted_root)
    train_clips = [clip for clip in clips if not clip.startswith(f"d{args.held_dataset}_")]
    held_clips = [clip for clip in clips if clip.startswith(f"d{args.held_dataset}_")]
    model, history = train_model(
        args.data_root,
        args.promoted_root,
        args.expert_root,
        train_clips,
        args.steps,
        args.crop_height,
        args.crop_width,
        args.seed,
        device,
        args.cache_training_frames,
        args.learning_rate,
    )
    result = evaluate(
        model,
        args.data_root,
        args.promoted_root,
        args.expert_root,
        held_clips,
        device,
    )
    promoted = result["overall"]["promoted"]
    fusion = result["overall"]["fusion"]
    result.update(
        {
            "held_dataset": args.held_dataset,
            "steps": args.steps,
            "seed": args.seed,
            "train_clips": train_clips,
            "history": history,
            "held_joint_J": float(
                np.mean([fusion[key] / promoted[key] for key in METRICS])
            ),
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
        }
    )
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict()}, args.checkpoint)
    result["checkpoint"] = str(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


def aggregate(args: argparse.Namespace) -> None:
    folds = [
        json.loads((args.fold_dir / f"held_d{dataset}.json").read_text())
        for dataset in range(1, 8)
    ]
    per_clip = {}
    for fold in folds:
        per_clip.update(fold["per_clip"])
    overall = {
        name: mean_rows([row[name] for row in per_clip.values()])
        for name in ("promoted", "expert", "fusion")
    }
    counts = {
        reference: {
            "all_three": sum(
                all(row["fusion"][key] < row[reference][key] for key in METRICS)
                for row in per_clip.values()
            ),
            **{
                key: sum(
                    row["fusion"][key] < row[reference][key]
                    for row in per_clip.values()
                )
                for key in METRICS
            },
        }
        for reference in ("promoted", "expert")
    }
    beats_both = all(
        overall["fusion"][key] < overall[reference][key]
        for reference in ("promoted", "expert")
        for key in METRICS
    )
    accepted = beats_both and counts["promoted"]["all_three"] >= 18
    output = {
        "protocol": {
            "status": "seed0_fixed_1000_step_dataset_lodo",
            "target_used": False,
            "features": (
                "p/W,e/W,|p-e|/W,gradient(p)/W,gradient(e)/W,left gray,"
                "promoted/expert right-warp residual"
            ),
            "warp": "x_R=x_L-d via shared projection(), invisible residual=0",
            "loss": "SmoothL1 + 0.1 endpoint-oracle BCE + 0.1(softBad1+softBad2)",
            "soft_bad_temperature_px": 0.25,
        },
        "folds": {f"dataset{fold['held_dataset']}": fold for fold in folds},
        "overall": overall,
        "per_clip": per_clip,
        "improved_clip_counts": counts,
        "acceptance": {
            "overall_beats_promoted_and_expert_all_three": beats_both,
            "at_least_18_of_24_all_three_vs_promoted": (
                counts["promoted"]["all_three"] >= 18
            ),
            "accepted": accepted,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"overall": overall, "counts": counts, "accepted": accepted}, indent=2))


def train_target(args: argparse.Namespace) -> None:
    device = torch.device(f"cuda:{args.gpu}")
    source_clips = clip_names(args.promoted_root)
    model, history = train_model(
        args.data_root,
        args.promoted_root,
        args.expert_root,
        source_clips,
        args.steps,
        args.crop_height,
        args.crop_width,
        args.seed,
        device,
        args.cache_training_frames,
        args.learning_rate,
    )
    target = evaluate(
        model,
        args.target_data_root,
        args.target_promoted_root,
        args.target_expert_root,
        clip_names(args.target_promoted_root),
        device,
    )
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict()}, args.checkpoint)
    target.update(
        {
            "protocol": {
                "status": "source_trained_fixed_recipe_held_validation",
                "warning": "target roots are evaluation-only and are not used for training",
                "steps": args.steps,
                "seed": args.seed,
            },
            "history": history,
            "checkpoint": str(args.checkpoint),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(target, indent=2) + "\n")


def main() -> None:
    args = parse_args()
    if args.mode == "train-fold":
        train_fold(args)
    elif args.mode == "aggregate":
        aggregate(args)
    else:
        train_target(args)


if __name__ == "__main__":
    main()
