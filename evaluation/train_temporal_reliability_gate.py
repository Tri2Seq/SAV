"""Train a clip-constant spatial reliability field on frozen predictions."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from temporal_reliability_gate import TemporalReliabilityGate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--crop_height", type=int, default=128)
    parser.add_argument("--crop_width", type=int, default=160)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--tv_weight", type=float, default=0.01)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    paths = sorted(args.cache_dir.glob("d*_k*.npz"))
    if not paths:
        raise RuntimeError(f"No cached clips found in {args.cache_dir}")
    clips = []
    for path in paths:
        data = np.load(path)
        clips.append(
            {
                key: torch.from_numpy(data[key]).cuda()
                for key in (
                    "features",
                    "primary",
                    "correction",
                    "ground_truth",
                    "valid",
                )
            }
        )

    model = TemporalReliabilityGate().cuda()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.steps
    )
    for step in range(1, args.steps + 1):
        batch = []
        for index in random.sample(range(len(clips)), args.batch_size):
            clip = clips[index]
            height, width = clip["correction"].shape
            top = random.randrange(height - args.crop_height + 1)
            left = random.randrange(width - args.crop_width + 1)
            region = (
                slice(top, top + args.crop_height),
                slice(left, left + args.crop_width),
            )
            batch.append(
                {
                    key: (
                        value[:, region[0], region[1]]
                        if value.ndim == 3
                        else value[region]
                    )
                    for key, value in clip.items()
                }
            )
        features = torch.stack([item["features"] for item in batch])
        primary = torch.stack([item["primary"] for item in batch])
        correction = torch.stack([item["correction"] for item in batch])
        target = torch.stack([item["ground_truth"] for item in batch])
        valid = torch.stack([item["valid"] for item in batch]).bool()

        gate = model(features)[:, 0]
        prediction = primary + gate[:, None] * correction[:, None]
        reference = primary + 0.5 * correction[:, None]
        error = F.smooth_l1_loss(
            prediction, target, beta=0.25, reduction="none"
        )
        reference_error = F.smooth_l1_loss(
            reference, target, beta=0.25, reduction="none"
        )
        valid_count = valid.flatten(1).sum(1).clamp_min(1)
        sample_loss = (error * valid).flatten(1).sum(1) / valid_count
        reference_loss = (
            (reference_error * valid).flatten(1).sum(1) / valid_count
        )
        data_loss = (sample_loss / reference_loss.detach().clamp_min(1e-3)).mean()
        tv_loss = (
            (gate[:, :, 1:] - gate[:, :, :-1]).abs().mean()
            + (gate[:, 1:] - gate[:, :-1]).abs().mean()
        )
        loss = data_loss + args.tv_weight * tv_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 100 == 0:
            print(
                f"step={step} loss={loss.item():.6f} "
                f"data={data_loss.item():.6f} tv={tv_loss.item():.6f} "
                f"gate={gate.mean().item():.4f}"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "steps": args.steps,
            "seed": args.seed,
            "input_channels": 8,
        },
        args.output,
    )
    print(args.output)


if __name__ == "__main__":
    main()
