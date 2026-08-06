"""Matched linear epipolar calibration for RGB-DINO and PPS features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_root", type=Path, required=True)
    parser.add_argument("--representation", choices=("rgb", "nearfield"), required=True)
    parser.add_argument("--train_clips", nargs="+", required=True)
    parser.add_argument("--val_clips", nargs="+", required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load(root: Path, clips: list[str], representation: str):
    left, right = [], []
    for clip in clips:
        for path in sorted((root / clip).glob("candidates_*.npz")):
            data = np.load(path)
            left.append(data[f"{representation}_left"])
            right.append(data[f"{representation}_right"])
    return (
        torch.from_numpy(np.concatenate(left)).half(),
        torch.from_numpy(np.concatenate(right)).half(),
    )


class Projection(nn.Module):
    def __init__(self, channels: int, output_channels: int = 64):
        super().__init__()
        self.linear = nn.Linear(channels, output_channels, bias=False)

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        left = F.normalize(self.linear(left), dim=-1)
        right = F.normalize(self.linear(right), dim=-1)
        return (left[:, None] * right).sum(dim=-1) / 0.07


@torch.inference_mode()
def evaluate(model: Projection, left: torch.Tensor, right: torch.Tensor) -> dict:
    logits = []
    for start in range(0, len(left), 2048):
        logits.append(model(left[start:start + 2048].float().cuda(),
                            right[start:start + 2048].float().cuda()).cpu())
    logits = torch.cat(logits)
    correct = logits.shape[1] // 2
    negative = torch.cat((logits[:, :correct], logits[:, correct + 1:]), dim=1)
    return {
        "points": len(left),
        "top1_pct": float((logits.argmax(dim=1) == correct).float().mean() * 100),
        "margin": float((logits[:, correct] - negative.max(dim=1).values).mean()),
        "pairwise_pct": float((logits[:, correct, None] > negative).float().mean() * 100),
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    train_left, train_right = load(args.cache_root, args.train_clips, args.representation)
    val_left, val_right = load(args.cache_root, args.val_clips, args.representation)
    model = Projection(train_left.shape[-1]).cuda()
    initial = evaluate(model, val_left, val_right)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(args.seed)
    target = torch.full((args.batch_size,), train_right.shape[1] // 2,
                        dtype=torch.long, device="cuda")
    history = []
    for step in range(1, args.steps + 1):
        indices = torch.randint(len(train_left), (args.batch_size,), generator=generator)
        logits = model(train_left[indices].float().cuda(), train_right[indices].float().cuda())
        loss = F.cross_entropy(logits, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 500 == 0:
            history.append({"step": step, "loss": float(loss.detach())})
            print(history[-1], flush=True)
    result = {
        "representation": args.representation,
        "seed": args.seed,
        "steps": args.steps,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "train_points": len(train_left),
        "initial": initial,
        "validation": evaluate(model.eval(), val_left, val_right),
        "history": history,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output.with_suffix(".pt"))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
