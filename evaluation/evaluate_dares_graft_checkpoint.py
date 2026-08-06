"""Compare one adapted SAV checkpoint before and after the DARES Q/V graft."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from stereoanyvideo.evaluation.probe_dares_vda_graft import (
    DARES_CHECKPOINT,
    RAW_FRAME_IDS,
    WINDOW_SIZE,
    branch_metrics,
    load_sequence,
    predict_window,
)
from stereoanyvideo.models.core.dares_graft import apply_dares_graft


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--base-only", action="store_true")
    return parser.parse_args()


def load_model(checkpoint: Path) -> torch.nn.Module:
    from stereoanyvideo.models.core.stereoanyvideo import StereoAnyVideo

    model = StereoAnyVideo(mixed_precision=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = state.get("model", state)
    state = state.get("state_dict", state)
    if next(iter(state)).startswith("module."):
        state = {
            key.removeprefix("module."): value for key, value in state.items()
        }
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def evaluate(
    checkpoint: Path,
    sequence: str,
    device: torch.device,
    graft: bool,
) -> dict:
    model = load_model(checkpoint)
    if graft:
        dares = torch.load(
            DARES_CHECKPOINT, map_location="cpu", weights_only=True
        )
        apply_dares_graft(model, dares)
    model = model.to(device)
    images, target = load_sequence(sequence)
    windows = []
    for start in range(0, len(RAW_FRAME_IDS), WINDOW_SIZE):
        end = start + WINDOW_SIZE
        prediction, seconds = predict_window(
            model, images[start:end], device
        )
        metrics = branch_metrics(prediction, target[start:end].to(device))
        windows.append({"metrics": metrics, "seconds": seconds})
    del model
    torch.cuda.empty_cache()
    keys = (
        "epe",
        "bad1_pct",
        "bad2_pct",
        "bad3_pct",
        "bias",
        "median_abs_error",
        "tce",
    )
    return {
        "mean": {
            key: float(
                np.mean([row["metrics"]["summary"][key] for row in windows])
            )
            for key in keys
        },
        "windows": windows,
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    base = evaluate(args.checkpoint, args.sequence, device, graft=False)
    if args.base_only:
        output = {
            "checkpoint": str(args.checkpoint.resolve()),
            "sequence": args.sequence,
            "base": base,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2) + "\n")
        print(json.dumps({"sequence": args.sequence, "base": base["mean"]}, indent=2))
        return
    graft = evaluate(args.checkpoint, args.sequence, device, graft=True)
    output = {
        "checkpoint": str(args.checkpoint.resolve()),
        "sequence": args.sequence,
        "base": base,
        "dares_graft": graft,
        "epe_improvement_pct": (
            100 * (1 - graft["mean"]["epe"] / base["mean"]["epe"])
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        json.dumps(
            {
                "sequence": args.sequence,
                "base": base["mean"],
                "dares_graft": graft["mean"],
                "epe_improvement_pct": output["epe_improvement_pct"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
