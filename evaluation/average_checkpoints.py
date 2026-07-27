"""Average compatible model checkpoints in weight space."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_model(path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return checkpoint["model"] if "model" in checkpoint else checkpoint


def main() -> None:
    args = parse_args()
    averaged = load_model(args.checkpoints[0])
    reference_keys = list(averaged)

    for path in args.checkpoints[1:]:
        model = load_model(path)
        if list(model) != reference_keys:
            raise RuntimeError(f"Incompatible state-dict keys in {path}")
        for key, tensor in model.items():
            if tensor.shape != averaged[key].shape:
                raise RuntimeError(f"Incompatible tensor shape for {key}")
            if tensor.is_floating_point():
                averaged[key].add_(tensor)
            elif not torch.equal(averaged[key], tensor):
                raise RuntimeError(f"Non-floating tensor differs for {key}")

    scale = 1.0 / len(args.checkpoints)
    for tensor in averaged.values():
        if tensor.is_floating_point():
            tensor.mul_(scale)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": averaged}, args.output)
    print(f"Averaged {len(args.checkpoints)} checkpoints into {args.output}")


if __name__ == "__main__":
    main()
