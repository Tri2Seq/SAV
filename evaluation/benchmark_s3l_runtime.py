#!/usr/bin/env python3
"""Benchmark S3L forward latency using the paper's FP32 batch-one protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from models.s3l import S3LDepthModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/s3l_scared.yaml"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--iterations", type=int, default=1000)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    height, width = config["data"]["image_size"]
    model_config = config["model"]
    model = S3LDepthModel(
        feature_channels=tuple(model_config["feature_channels"]),
        hidden_channels=model_config["temporal_hidden_channels"],
        cost_groups=model_config["cost_groups"],
        disparity_min=model_config["disparity_min"],
        disparity_max=model_config["disparity_max"],
        disparity_levels=model_config["disparity_levels"],
    ).cuda().eval()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model.set_training_stage(3)
    left = torch.rand(1, 3, height, width, device="cuda")
    right = torch.rand_like(left)
    intrinsics = torch.tensor(
        [[[500.0, 0.0, width / 2], [0.0, 500.0, height / 2], [0.0, 0.0, 1.0]]],
        device="cuda",
    )
    focal_baseline = torch.tensor([25.0], device="cuda")
    recurrent = None
    with torch.inference_mode():
        for _ in range(args.warmup):
            _, recurrent = model.forward_step(left, right, intrinsics, focal_baseline, recurrent)
        torch.cuda.synchronize()
        timings = []
        for _ in range(args.iterations):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            _, recurrent = model.forward_step(left, right, intrinsics, focal_baseline, recurrent)
            end.record()
            torch.cuda.synchronize()
            timings.append(start.elapsed_time(end))
    values = np.asarray(timings)
    result = {
        "protocol": {
            "precision": "FP32",
            "batch_size": 1,
            "input_height": height,
            "input_width": width,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "io_excluded": True,
            "stage": 3,
        },
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "latency_ms": {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "p90": float(np.percentile(values, 90)),
            "p99": float(np.percentile(values, 99)),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
