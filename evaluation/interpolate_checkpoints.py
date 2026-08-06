"""Create WiSE-FT model checkpoints by linear weight interpolation."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--alphas", type=float, nargs="+", default=[0.25, 0.5, 0.75]
    )
    return parser.parse_args()


def model_state(path: Path) -> OrderedDict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu")
    return checkpoint.get("model", checkpoint)


def main() -> None:
    args = parse_args()
    base = model_state(args.base)
    target = model_state(args.target)
    if base.keys() != target.keys():
        raise ValueError("Checkpoint model keys do not match")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for alpha in args.alphas:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"Alpha must be in [0, 1], got {alpha}")
        interpolated = OrderedDict()
        for name, base_tensor in base.items():
            target_tensor = target[name]
            if base_tensor.shape != target_tensor.shape:
                raise ValueError(f"Shape mismatch for {name}")
            if base_tensor.is_floating_point():
                interpolated[name] = torch.lerp(
                    base_tensor, target_tensor.to(base_tensor.dtype), alpha
                )
            else:
                interpolated[name] = base_tensor.clone()

        label = f"{round(alpha * 100):03d}"
        output_path = args.output_dir / f"alpha_{label}.pth"
        torch.save(
            {
                "model": interpolated,
                "wise_ft": {
                    "base": str(args.base),
                    "target": str(args.target),
                    "alpha_target": alpha,
                },
            },
            output_path,
        )
        print(f"Wrote alpha={alpha:g} to {output_path}")


if __name__ == "__main__":
    main()
