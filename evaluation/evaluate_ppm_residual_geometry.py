"""Evaluate a frozen residual-geometry checkpoint on d1--d7 only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from probe_ppm_sparse_posterior import (
    RELEASED_CHECKPOINT_SHA256, file_sha256, load_model,
)
from train_ppm_residual_geometry import (
    ResidualGeometry, full_validation, install_adapter, read_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ppmstereo_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--raw_scale", action="store_true")
    parser.add_argument(
        "--zero_gate", choices=("none", "cosine", "highpass", "gradient"),
        default="none",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if file_sha256(args.checkpoint) != RELEASED_CHECKPOINT_SHA256:
        raise ValueError("evaluation requires the released PPMStereo checkpoint")
    adapter = ResidualGeometry(raw_scale=args.raw_scale).cuda()
    adapter.load_state_dict(
        torch.load(args.adapter, map_location="cuda", weights_only=True)
    )
    if args.zero_gate != "none":
        index = {"cosine": 0, "highpass": 1, "gradient": 2}[args.zero_gate]
        adapter.gates.data[index] = 0
    adapter.eval()
    install_adapter(adapter, args.ppmstereo_root)
    model = load_model(args)
    clips = read_manifest(args.manifest)
    result = {
        "checkpoint_sha256": RELEASED_CHECKPOINT_SHA256,
        "adapter": str(args.adapter),
        "raw_scale": args.raw_scale,
        "zero_gate": args.zero_gate,
        "gates": adapter.gates.detach().cpu().tolist(),
        "validation": full_validation(model, args.data_root, clips),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
