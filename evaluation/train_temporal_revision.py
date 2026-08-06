"""Train one small temporal posterior head over PPMStereo hypotheses."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


DISPARITY_SCALE = 128.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--temporal_kernel", type=int, choices=(1, 3, 5), required=True)
    parser.add_argument("--temporal_weight", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def dataset_id(clip: str) -> int:
    match = re.fullmatch(r"d([1-7])k(\d+)", clip)
    if match is None:
        raise ValueError(f"invalid or forbidden clip: {clip}")
    return int(match.group(1))


class TemporalRevision(nn.Module):
    """Anchor-preserving posterior mean with lightweight temporal evidence."""

    def __init__(self, in_channels: int, temporal_kernel: int) -> None:
        super().__init__()
        width = 32
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1),
            nn.GroupNorm(8, width),
            nn.SiLU(inplace=True),
        )
        self.temporal = nn.Sequential(
            nn.Conv3d(
                width, width, (temporal_kernel, 1, 1),
                padding=(temporal_kernel // 2, 0, 0), groups=width,
            ),
            nn.Conv3d(width, width, 1),
            nn.SiLU(inplace=True),
        )
        self.output = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        frames = features.shape[0]
        hidden = self.stem(features)
        temporal = self.temporal(hidden.permute(1, 0, 2, 3)[None])[0]
        hidden = hidden + temporal.permute(1, 0, 2, 3)
        return 32.0 * torch.tanh(self.output(hidden))


def pairwise_consistency(
    transported: torch.Tensor,
    transported_valid: torch.Tensor,
    target_candidates: torch.Tensor,
    target_valid: torch.Tensor,
) -> torch.Tensor:
    difference = (transported[:, :, None] - target_candidates[:, None]).abs()
    valid = transported_valid[:, :, None] & target_valid[:, None]
    return difference.masked_fill(~valid, 128.0).amin(dim=2).clamp_max(128.0)


def build_features(payload: dict, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    candidates = payload["candidates_native_px"].to(device).float()
    valid = payload["candidate_valid"].to(device)
    anchor = candidates[:, :1]
    offsets = ((candidates - anchor) / 32.0).clamp(-4.0, 4.0)
    energy = payload["observation_energy"].to(device).float()
    energy = (energy - energy.mean(dim=1, keepdim=True)) / energy.std(
        dim=1, keepdim=True
    ).clamp_min(1e-3)

    forward = torch.zeros_like(candidates)
    forward[:-1] = pairwise_consistency(
        payload["transported_candidate_native_px"].to(device).float(),
        payload["transport_valid"].to(device),
        candidates[1:], valid[1:],
    ) / 32.0
    backward = torch.zeros_like(candidates)
    backward[1:] = pairwise_consistency(
        payload["backward_transported_candidate_native_px"].to(device).float(),
        payload["backward_transport_valid"].to(device),
        candidates[:-1], valid[:-1],
    ) / 32.0

    forward_match = torch.zeros_like(candidates)
    forward_match[:-1] = payload["right_match_score"].to(device).float()
    backward_match = torch.zeros_like(candidates)
    backward_match[1:] = payload["backward_right_match_score"].to(device).float()
    left_match = torch.zeros(
        candidates.shape[0], 2, *candidates.shape[-2:], device=device
    )
    left_match[:-1, 0] = payload["left_match_score"].to(device).float()
    left_match[1:, 1] = payload["backward_left_match_score"].to(device).float()

    features = torch.cat(
        (
            offsets, energy, valid.float(), forward, backward,
            forward_match, backward_match, left_match,
        ), dim=1,
    )
    return features, candidates


def load_target(data_root: Path, clip: str) -> torch.Tensor:
    did = dataset_id(clip)
    keyframe = int(clip.split("k")[1])
    paths = sorted(
        (data_root / f"dataset_{did}" / f"keyframe_{keyframe}" / "data/disparity")
        .glob("*.png")
    )[:20]
    target = [
        cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32)
        / DISPARITY_SCALE
        for path in paths
    ]
    return torch.from_numpy(np.stack(target))


def predict(
    model: nn.Module, payload: dict, device: torch.device,
) -> torch.Tensor:
    features, _ = build_features(payload, device)
    coarse_residual = model(features)
    anchor = payload["anchor_full_native_px"].to(device).float()[:, None]
    residual = F.interpolate(
        coarse_residual, size=anchor.shape[-2:], mode="bilinear",
        align_corners=False,
    )
    return (anchor + residual)[:, 0]


def training_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    temporal_weight: float,
) -> torch.Tensor:
    valid = torch.isfinite(target) & (target > 0)
    error = prediction - target
    spatial = F.smooth_l1_loss(
        prediction[valid], target[valid], beta=1.0, reduction="none"
    )
    disparity_weight = 1.0 + (target[valid] / 96.0).clamp(max=2.0)
    loss = (spatial * disparity_weight).mean()
    if temporal_weight > 0:
        temporal_valid = valid[1:] & valid[:-1]
        temporal_error = (
            (prediction[1:] - prediction[:-1])
            - (target[1:] - target[:-1])
        ).abs()
        loss = loss + temporal_weight * temporal_error[temporal_valid].mean()
    return loss


def metrics(
    prediction: torch.Tensor, target: torch.Tensor, depth_to_disparity: float,
) -> dict[str, float]:
    prediction = prediction.cpu().numpy()
    target = target.cpu().numpy()
    rows = []
    depths = []
    target_depths = []
    masks = []
    for pred, gt in zip(prediction, target):
        valid = np.isfinite(pred) & (pred > 0) & np.isfinite(gt) & (gt > 0)
        error = np.abs(pred - gt)[valid]
        depth = depth_to_disparity / np.maximum(pred, 1e-6)
        target_depth = depth_to_disparity / np.maximum(gt, 1e-6)
        depth_error = np.abs(depth - target_depth)[valid]
        rows.append(
            {
                "epe": float(error.mean()),
                "bad2": float((error > 2.0).mean() * 100.0),
                "mae": float(depth_error.mean()),
            }
        )
        depths.append(depth)
        target_depths.append(target_depth)
        masks.append(valid)
    dtce = []
    for index in range(len(depths) - 1):
        valid = masks[index] & masks[index + 1]
        residual = (
            (depths[index + 1] - depths[index])
            - (target_depths[index + 1] - target_depths[index])
        )
        dtce.append(float(np.abs(residual[valid]).mean()))
    return {
        "epe": float(np.mean([row["epe"] for row in rows])),
        "bad2": float(np.mean([row["bad2"] for row in rows])),
        "mae_mm": float(np.mean([row["mae"] for row in rows])),
        "dtce_mm": float(np.mean(dtce)),
    }


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    data_root: Path,
    clips: list[str],
    payloads: dict[str, dict],
    targets: dict[str, torch.Tensor],
    device: torch.device,
) -> dict:
    per_clip = {}
    for clip in clips:
        payload = payloads[clip]
        target = targets[clip]
        prediction = predict(model, payload, device)
        did = dataset_id(clip)
        keyframe = int(clip.split("k")[1])
        calibration = json.loads(
            (data_root / f"dataset_{did}" / f"keyframe_{keyframe}"
             / "stereo_calib.json").read_text()
        )
        scale = -float(calibration["P2"]["data"][3])
        per_clip[clip] = metrics(prediction, target, scale)
    macro = {
        key: float(np.mean([row[key] for row in per_clip.values()]))
        for key in ("epe", "bad2", "mae_mm", "dtce_mm")
    }
    return {"macro": macro, "per_clip": per_clip}


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    clips = sorted(path.stem for path in args.cache_dir.glob("d*.pt"))
    train_clips = [clip for clip in clips if dataset_id(clip) <= 5]
    val_clips = [clip for clip in clips if dataset_id(clip) >= 6]
    if not train_clips or not val_clips:
        raise RuntimeError("cache must contain datasets1--5 and datasets6--7")

    payloads = {
        clip: torch.load(
            args.cache_dir / f"{clip}.pt", map_location="cpu",
            weights_only=False,
        )
        for clip in clips
    }
    targets = {clip: load_target(args.data_root, clip) for clip in clips}
    sample = payloads[train_clips[0]]
    features, _ = build_features(sample, device)
    model = TemporalRevision(features.shape[1], args.temporal_kernel).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    initial = evaluate(
        model, args.data_root, val_clips, payloads, targets, device
    )
    best_epe = initial["macro"]["epe"]
    torch.save(model.state_dict(), args.output_dir / "best.pt")
    history = []
    print(json.dumps({"epoch": 0, "validation": initial["macro"]}), flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = train_clips.copy()
        random.shuffle(order)
        losses = []
        for clip in order:
            payload = payloads[clip]
            target = targets[clip].to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = predict(model, payload, device)
            loss = training_loss(prediction, target, args.temporal_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            model.eval()
            validation = evaluate(
                model, args.data_root, val_clips, payloads, targets, device
            )
            record = {
                "epoch": epoch,
                "loss": float(np.mean(losses)),
                "validation": validation["macro"],
            }
            history.append(record)
            print(json.dumps(record), flush=True)
            if validation["macro"]["epe"] < best_epe:
                best_epe = validation["macro"]["epe"]
                torch.save(model.state_dict(), args.output_dir / "best.pt")

    model.load_state_dict(
        torch.load(args.output_dir / "best.pt", map_location=device,
                   weights_only=True)
    )
    model.eval()
    validation = evaluate(
        model, args.data_root, val_clips, payloads, targets, device
    )
    summary = {
        "seed": args.seed,
        "temporal_kernel": args.temporal_kernel,
        "temporal_weight": args.temporal_weight,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "train_clips": train_clips,
        "val_clips": val_clips,
        "initial_validation": initial,
        "best_validation": validation,
        "history": history,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"final": summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
