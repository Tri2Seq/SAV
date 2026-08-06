"""Calibrate one global RGC commitment-reversal threshold on d1--d7."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train_rgc_selector import RGC, load_clip, read_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=("node", "forward", "bidirectional", "shuffled"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


@torch.inference_mode()
def collect(
    model: RGC, cache_dir: Path, clips: list[str], mode: str,
    device: torch.device,
) -> dict[str, np.ndarray]:
    values: dict[str, list[np.ndarray]] = {
        "margin": [], "anchor_error": [], "alternative_error": [],
        "anchor_bad2": [], "alternative_bad2": [],
    }
    for clip in clips:
        batch = load_clip(cache_dir / f"{clip}.pt", device)
        logits = model(batch, mode)
        alternative_score, alternative_index = logits[:, 1:].max(dim=1)
        selected_index = alternative_index + 1
        alternative = batch["candidates_native_px"].gather(
            1, selected_index[:, None]
        )[:, 0]
        target = batch["target_native_px"]
        valid = batch["target_valid"] & batch["candidate_valid"][:, 0]
        anchor_error = (batch["candidates_native_px"][:, 0] - target).abs()
        alternative_error = (alternative - target).abs()
        values["margin"].append((alternative_score - logits[:, 0])[valid].cpu().numpy())
        values["anchor_error"].append(anchor_error[valid].cpu().numpy())
        values["alternative_error"].append(alternative_error[valid].cpu().numpy())
        values["anchor_bad2"].append((anchor_error[valid] > 2).cpu().numpy())
        values["alternative_bad2"].append((alternative_error[valid] > 2).cpu().numpy())
    return {key: np.concatenate(parts) for key, parts in values.items()}


def exact_risk_curve(values: dict[str, np.ndarray]) -> dict[str, float]:
    order = np.argsort(-values["margin"])
    margin = values["margin"][order]
    delta_epe = (
        values["alternative_error"] - values["anchor_error"]
    )[order]
    delta_bad2 = (
        values["alternative_bad2"].astype(np.int64)
        - values["anchor_bad2"].astype(np.int64)
    )[order]
    cumulative_epe = np.concatenate(([0.0], np.cumsum(delta_epe)))
    cumulative_bad2 = np.concatenate(([0], np.cumsum(delta_bad2)))
    group_ends = np.flatnonzero(np.r_[margin[:-1] != margin[1:], True]) + 1
    choices = np.r_[0, group_ends]
    best = int(choices[np.argmin(cumulative_epe[choices])])
    threshold = (
        float("inf") if best == 0
        else float(np.nextafter(margin[best - 1], -np.inf))
    )
    pixels = len(margin)
    anchor_epe = float(values["anchor_error"].mean())
    anchor_bad2 = float(values["anchor_bad2"].mean() * 100.0)
    beneficial = int((delta_epe[:best] < 0).sum())
    harmful = int((delta_epe[:best] > 0).sum())
    return {
        "threshold": threshold,
        "pixels": pixels,
        "selected_pixels": best,
        "switch_percent": 100.0 * best / pixels,
        "anchor_epe": anchor_epe,
        "epe": anchor_epe + float(cumulative_epe[best]) / pixels,
        "anchor_bad2": anchor_bad2,
        "bad2": anchor_bad2 + 100.0 * float(cumulative_bad2[best]) / pixels,
        "beneficial_switches": beneficial,
        "harmful_switches": harmful,
        "net_epe_sum": float(cumulative_epe[best]),
        "minimum_selected_margin": threshold,
        "maximum_selected_margin": float(margin[0]) if best else float("nan"),
    }


def main() -> None:
    args = parse_args()
    device = torch.device("cuda")
    model = RGC().to(device)
    model.load_state_dict(
        torch.load(args.checkpoint, map_location=device, weights_only=True)
    )
    model.eval()
    clips = read_manifest(args.manifest)
    result = {
        "mode": args.mode,
        "clips": clips,
        "risk_curve": exact_risk_curve(
            collect(model, args.cache_dir, clips, args.mode, device)
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
