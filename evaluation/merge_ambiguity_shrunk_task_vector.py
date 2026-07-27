"""Merge adaptation seeds with positive-part empirical-Bayes shrinkage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapted", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def load_model(path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "model" in checkpoint:
        return checkpoint["model"]
    if "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    return checkpoint


def main() -> None:
    args = parse_args()
    if len(args.adapted) < 3:
        raise ValueError("at least three adapted checkpoints are required")
    base = load_model(args.base)
    adapted = [load_model(path) for path in args.adapted]
    keys = list(base)
    for path, state in zip(args.adapted, adapted):
        if list(state) != keys:
            raise RuntimeError(f"incompatible state-dict keys in {path}")

    merged = {}
    rows = []
    seed_count = len(adapted)
    for key, base_tensor in base.items():
        if not base_tensor.is_floating_point():
            if any(
                not torch.equal(state[key], base_tensor)
                for state in adapted
            ):
                raise RuntimeError(f"non-floating state differs for {key}")
            merged[key] = base_tensor
            continue
        task_vectors = torch.stack(
            [state[key].float() - base_tensor.float() for state in adapted]
        )
        mean = task_vectors.mean(dim=0)
        sample_variance = task_vectors.var(dim=0, unbiased=True)
        mean_noise = sample_variance / seed_count
        signal = (mean.square() - mean_noise).clamp_min(0)
        shrinkage = signal / (signal + mean_noise).clamp_min(1e-20)
        merged_tensor = base_tensor.float() + shrinkage * mean
        merged[key] = merged_tensor.to(base_tensor.dtype)
        rows.append(
            {
                "name": key,
                "parameters": base_tensor.numel(),
                "mean_shrinkage": float(shrinkage.mean()),
                "retained_task_energy": float(
                    (shrinkage * mean).square().sum()
                    / mean.square().sum().clamp_min(1e-20)
                ),
                "zero_fraction": float((shrinkage == 0).float().mean()),
            }
        )

    total_parameters = sum(row["parameters"] for row in rows)
    report = {
        "base": str(args.base),
        "adapted": [str(path) for path in args.adapted],
        "estimator": (
            "positive-part empirical Bayes: "
            "tau2=max(mean^2-var/S,0), shrink=tau2/(tau2+var/S)"
        ),
        "floating_parameters": total_parameters,
        "weighted_mean_shrinkage": sum(
            row["parameters"] * row["mean_shrinkage"] for row in rows
        )
        / total_parameters,
        "weighted_zero_fraction": sum(
            row["parameters"] * row["zero_fraction"] for row in rows
        )
        / total_parameters,
        "tensors": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": merged}, args.output)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "tensors"}, indent=2))


if __name__ == "__main__":
    main()
