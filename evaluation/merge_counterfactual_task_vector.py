"""Cancel shared SceneFlow drift and retain the distribution-specific update."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def model_state(path: Path):
    state = torch.load(path, map_location="cpu")
    if "model" in state:
        state = state["model"]
    return state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--original", type=Path, nargs="+", required=True)
    parser.add_argument("--aligned", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.original) != len(args.aligned):
        parser.error("--original and --aligned must contain the same number of runs")

    base = model_state(args.base)
    originals = [model_state(path) for path in args.original]
    aligned = [model_state(path) for path in args.aligned]
    if any(state.keys() != base.keys() for state in originals + aligned):
        raise ValueError("Checkpoint parameter keys do not match")

    merged = {}
    for key, value in base.items():
        if torch.is_floating_point(value):
            delta = torch.zeros_like(value)
            for source, target in zip(originals, aligned):
                delta.add_(target[key] - source[key])
            merged[key] = value + delta / len(originals)
        else:
            merged[key] = value

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": merged,
            "base": str(args.base),
            "original": [str(path) for path in args.original],
            "aligned": [str(path) for path in args.aligned],
        },
        args.output,
    )
    print(f"Wrote counterfactual task vector checkpoint to {args.output}")


if __name__ == "__main__":
    main()
