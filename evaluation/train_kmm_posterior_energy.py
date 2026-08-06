"""Train a narrow-band stereo posterior around a metric disparity prior."""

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

from probe_apct_candidate_recall import (
    candidate_scores,
    extract_features,
    load_checkpoint,
    load_images,
)
from stereoanyvideo.models.core.stereoanyvideo import StereoAnyVideo


OFFSETS = torch.arange(-16, 17, dtype=torch.float32)


class PosteriorEnergy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(35, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
        )
        self.logits = nn.Conv2d(64, len(OFFSETS), 1)
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)

    def forward(self, evidence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.logits(self.body(evidence))
        probability = logits.softmax(dim=1)
        correction = (
            probability
            * OFFSETS.to(logits.device)[None, :, None, None]
        ).sum(dim=1, keepdim=True)
        return logits, correction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cache", "train-eval"), required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--cache_root", type=Path, required=True)
    parser.add_argument("--current_root", type=Path, required=True)
    parser.add_argument("--kmm_root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--clips")
    parser.add_argument("--train_clips")
    parser.add_argument("--eval_clips")
    parser.add_argument("--center", choices=("kmm", "current"), default="kmm")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model_output", type=Path)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def names(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def disparity_stack(root: Path, clip: str, count: int) -> torch.Tensor:
    return torch.from_numpy(
        np.stack(
            [
                np.load(root / clip / f"disparity_{index:05d}.npy")
                .astype(np.float32)
                .squeeze()
                for index in range(count)
            ]
        )
    ).cuda()


@torch.inference_mode()
def cache_clip(
    model: StereoAnyVideo,
    args: argparse.Namespace,
    clip: str,
) -> None:
    clip_dir = args.data_root / clip
    count = min(
        args.max_frames,
        len(list((clip_dir / "data/left_rectified").glob("*.png"))),
    )
    native = cv2.imread(
        str(sorted((clip_dir / "data/left_rectified").glob("*.png"))[0])
    )
    input_width = round(native.shape[1] * args.input_height / native.shape[0])
    left, right = load_images(
        clip_dir, count, args.input_height, input_width
    )
    left_features = []
    right_features = []
    for start in range(0, count, 4):
        left_feature, right_feature = extract_features(
            model, left[start : start + 4], right[start : start + 4]
        )
        left_features.append(left_feature)
        right_features.append(right_feature)
    left_feature = torch.cat(left_features)
    right_feature = torch.cat(right_features)

    args.cache_root.mkdir(parents=True, exist_ok=True)
    for center_name, center_root in (
        ("current", args.current_root),
        ("kmm", args.kmm_root),
    ):
        if center_root is None:
            continue
        center = disparity_stack(center_root, clip, count)
        score_chunks = []
        for start in range(0, count, 2):
            _, normalized = candidate_scores(
                left_feature[start : start + 2],
                right_feature[start : start + 2],
                center[start : start + 2],
                OFFSETS.cuda(),
            )
            score_chunks.append(normalized.cpu())
        score = torch.cat(score_chunks).numpy().astype(np.float16)
        np.savez(
            args.cache_root / f"{clip}_{center_name}.npz",
            correlation=score,
        )
        print(
            json.dumps(
                {
                    "clip": clip,
                    "center": center_name,
                    "shape": list(score.shape),
                }
            ),
            flush=True,
        )


def cache(args: argparse.Namespace) -> None:
    if args.checkpoint is None or not names(args.clips):
        raise ValueError("cache requires --checkpoint and --clips")
    model = StereoAnyVideo(mixed_precision=False)
    load_checkpoint(model, args.checkpoint)
    model.cuda().eval()
    for clip in names(args.clips):
        cache_clip(model, args, clip)


def target_path(data_root: Path, clip: str, index: int) -> Path:
    return (
        data_root / clip / "data/disparity" / f"{index:06d}.png"
    )


def load_native(
    args: argparse.Namespace,
    clip: str,
    index: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    center_root = args.kmm_root if args.center == "kmm" else args.current_root
    if center_root is None:
        raise ValueError("KMM center requires --kmm_root")
    center = torch.from_numpy(
        np.load(center_root / clip / f"disparity_{index:05d}.npy")
        .astype(np.float32)
        .squeeze()
    )[None, None].cuda()
    current = torch.from_numpy(
        np.load(args.current_root / clip / f"disparity_{index:05d}.npy")
        .astype(np.float32)
        .squeeze()
    )[None, None].cuda()
    target = torch.from_numpy(
        cv2.imread(
            str(target_path(args.data_root, clip, index)),
            cv2.IMREAD_UNCHANGED,
        ).astype(np.float32)
        / 128.0
    )[None, None].cuda()
    if args.center == "current" or index == 0:
        support = torch.ones_like(center, dtype=torch.bool)
    else:
        support = (center - current).abs() > 1e-3
    calibration = json.loads(
        (args.data_root / clip / "stereo_calib.json").read_text()
    )
    depth_to_disparity = -float(calibration["P2"]["data"][3])
    return center, target, support, depth_to_disparity


def evidence(
    correlation: torch.Tensor,
    center: torch.Tensor,
    support: torch.Tensor,
) -> torch.Tensor:
    height, width = correlation.shape[-2:]
    score = correlation.float()
    score = (score - score.mean(dim=1, keepdim=True)) / (
        score.std(dim=1, keepdim=True) + 1e-4
    )
    center_small = F.interpolate(
        center, (height, width), mode="bilinear", align_corners=False
    )
    support_small = F.interpolate(
        support.float(), (height, width), mode="nearest"
    )
    return torch.cat((score, center_small / center.shape[-1], support_small), dim=1)


def soft_label_loss(
    logits: torch.Tensor,
    residual: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    position = (residual + 16).clamp(0, len(OFFSETS) - 1)
    lower = position.floor().long()
    upper = (lower + 1).clamp(max=len(OFFSETS) - 1)
    weight = position - lower.float()
    log_probability = logits.log_softmax(dim=1)
    lower_logp = torch.gather(log_probability, 1, lower)
    upper_logp = torch.gather(log_probability, 1, upper)
    loss = -(1 - weight) * lower_logp - weight * upper_logp
    return loss[valid].mean()


def cached_records(
    args: argparse.Namespace, clips: list[str]
) -> tuple[list[tuple[str, int]], dict[str, torch.Tensor]]:
    records = []
    cache_data = {}
    for clip in clips:
        path = args.cache_root / f"{clip}_{args.center}.npz"
        with np.load(path) as arrays:
            correlation = torch.from_numpy(
                arrays["correlation"].astype(np.float32)
            )
        cache_data[clip] = correlation
        records.extend((clip, index) for index in range(len(correlation)))
    return records, cache_data


def train(args: argparse.Namespace) -> tuple[PosteriorEnergy, list[dict]]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    records, cache_data = cached_records(args, names(args.train_clips))
    model = PosteriorEnergy().cuda().train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    history = []
    for step in range(1, args.steps + 1):
        clip, index = random.choice(records)
        correlation = cache_data[clip][index][None].cuda()
        center, target, support, _ = load_native(args, clip, index)
        height, width = correlation.shape[-2:]
        center_small = F.interpolate(
            center, (height, width), mode="bilinear", align_corners=False
        )
        target_small = F.interpolate(
            target, (height, width), mode="nearest"
        )
        support_small = F.interpolate(
            support.float(), (height, width), mode="nearest"
        ).bool()
        valid = (
            (target_small > 0)
            & (center_small > 0)
            & torch.isfinite(center_small)
            & support_small
        )
        logits, correction = model(evidence(correlation, center, support))
        prediction = center_small + correction
        smooth = F.smooth_l1_loss(
            prediction[valid], target_small[valid]
        )
        classification = soft_label_loss(
            logits,
            (target_small - center_small).clamp(-16, 16),
            valid,
        )
        loss = smooth + 0.1 * classification
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == args.steps:
            row = {
                "step": step,
                "loss": float(loss.detach()),
                "smooth_l1": float(smooth.detach()),
                "classification": float(classification.detach()),
            }
            history.append(row)
            print(json.dumps(row), flush=True)
    return model.eval(), history


def metric_row(
    prediction: torch.Tensor,
    target: torch.Tensor,
    depth_to_disparity: float,
) -> dict[str, float]:
    valid = (
        (target > 0)
        & (prediction > 0)
        & torch.isfinite(prediction)
    )
    error = (prediction[valid] - target[valid]).abs()
    depth_error = (
        depth_to_disparity / prediction[valid]
        - depth_to_disparity / target[valid]
    ).abs()
    return {
        "epe_px": float(error.mean()),
        "bad2_pct": float((error > 2).float().mean() * 100),
        "mae_mm": float(depth_error.mean()),
    }


def mean_rows(rows: list[dict]) -> dict[str, float]:
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in ("epe_px", "bad2_pct", "mae_mm")
    }


@torch.inference_mode()
def evaluate(args: argparse.Namespace, model: PosteriorEnergy) -> dict:
    per_clip = {}
    _, cache_data = cached_records(args, names(args.eval_clips))
    for clip in names(args.eval_clips):
        rows = {"center": [], "posterior": []}
        for index, correlation_cpu in enumerate(cache_data[clip]):
            correlation = correlation_cpu[None].cuda()
            center, target, support, scale = load_native(
                args, clip, index
            )
            _, correction_small = model(
                evidence(correlation, center, support)
            )
            correction = F.interpolate(
                correction_small,
                size=center.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            prediction = center + correction * support
            rows["center"].append(metric_row(center, target, scale))
            rows["posterior"].append(metric_row(prediction, target, scale))
        per_clip[clip] = {
            method: mean_rows(values) for method, values in rows.items()
        }
        print(json.dumps({"evaluated": clip}), flush=True)
    overall = {
        method: mean_rows([row[method] for row in per_clip.values()])
        for method in ("center", "posterior")
    }
    improvements = {
        key: 100 * (1 - overall["posterior"][key] / overall["center"][key])
        for key in overall["center"]
    }
    return {
        "protocol": {
            "center": args.center,
            "train_clips": names(args.train_clips),
            "eval_clips": names(args.eval_clips),
            "steps": args.steps,
            "seed": args.seed,
            "offsets_px": OFFSETS.tolist(),
            "datasets8_9_used": False,
        },
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "overall": overall,
        "relative_improvement_percent": improvements,
        "per_clip": per_clip,
    }


def train_eval(args: argparse.Namespace) -> None:
    if args.output is None or args.model_output is None:
        raise ValueError("train-eval requires --output and --model_output")
    model, history = train(args)
    result = evaluate(args, model)
    result["history"] = history
    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "protocol": result["protocol"]}, args.model_output)
    result["model_output"] = str(args.model_output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["overall"], indent=2))


def main() -> None:
    args = parse_args()
    if args.mode == "cache":
        cache(args)
    else:
        train_eval(args)


if __name__ == "__main__":
    main()
