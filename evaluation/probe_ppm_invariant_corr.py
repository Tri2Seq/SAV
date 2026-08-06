"""Probe illumination-invariant residual correlation in released PPMStereo.

The recurrent decoder and checkpoint remain unchanged.  A parameter-free
auxiliary correlation is variance-matched to the native dot-product volume and
added as residual evidence.  This is a representation gate, not a trained
adaptation result.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_ppm_sparse_posterior import (
    RELEASED_CHECKPOINT_SHA256,
    file_sha256,
    load_model,
    predict_same_run,
    read_clip,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ppmstereo_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument(
        "--mode", choices=("none", "cosine", "highpass", "gradient", "composite"),
        required=True,
    )
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--valid_iters", type=int, default=20)
    return parser.parse_args()


def normalized(feature: torch.Tensor) -> torch.Tensor:
    channels = feature.shape[1]
    return F.normalize(feature.float(), dim=1, eps=1e-6) * channels ** 0.25


def highpass(feature: torch.Tensor) -> torch.Tensor:
    return normalized(feature - F.avg_pool2d(feature, 9, stride=1, padding=4))


def gradient(feature: torch.Tensor) -> torch.Tensor:
    left = F.pad(feature[..., :-1], (1, 0, 0, 0), mode="replicate")
    up = F.pad(feature[..., :-1, :], (0, 0, 1, 0), mode="replicate")
    return normalized((feature - left) + (feature - up))


def all_pairs(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width_left = left.shape
    width_right = right.shape[-1]
    corr = torch.einsum("aijk,aijh->ajkh", left, right)
    return corr.reshape(batch, height, width_left, 1, width_right) / math.sqrt(channels)


def install_invariant_correlation(mode: str) -> None:
    from models.core.corr import CorrBlock1D

    def invariant_corr(fmap1: torch.Tensor, fmap2: torch.Tensor) -> torch.Tensor:
        raw = all_pairs(fmap1.float(), fmap2.float())
        if mode == "cosine":
            auxiliary = all_pairs(normalized(fmap1), normalized(fmap2))
        elif mode == "highpass":
            auxiliary = all_pairs(highpass(fmap1), highpass(fmap2))
        elif mode == "gradient":
            auxiliary = all_pairs(gradient(fmap1), gradient(fmap2))
        else:
            auxiliary = sum(
                all_pairs(transform(fmap1), transform(fmap2))
                for transform in (normalized, highpass, gradient)
            ) / 3.0
        raw_std = raw.std(dim=-1, keepdim=True).clamp_min(1e-4)
        auxiliary = auxiliary - auxiliary.mean(dim=-1, keepdim=True)
        auxiliary = auxiliary * (
            raw_std / auxiliary.std(dim=-1, keepdim=True).clamp_min(1e-4)
        )
        return raw + auxiliary

    CorrBlock1D.corr = staticmethod(invariant_corr)


def summarize(prediction: np.ndarray, targets: list[np.ndarray]) -> dict[str, float]:
    errors = []
    for frame, target in enumerate(targets):
        valid = (
            np.isfinite(target) & (target > 0)
            & np.isfinite(prediction[frame]) & (prediction[frame] > 0)
        )
        errors.append(np.abs(prediction[frame] - target)[valid])
    return {
        "epe": float(np.mean([error.mean() for error in errors])),
        "bad2": float(np.mean([(error > 2).mean() for error in errors]) * 100.0),
    }


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if any(int(clip[1]) > 7 for clip in args.clips):
        raise ValueError("datasets8--9 are locked final tests")
    if file_sha256(args.checkpoint) != RELEASED_CHECKPOINT_SHA256:
        raise ValueError("probe requires the released PPMStereo checkpoint")
    sys.path.insert(0, str(args.ppmstereo_root))
    if args.mode != "none":
        install_invariant_correlation(args.mode)
    model = load_model(args)
    results = {}
    for clip in args.clips:
        left, right, targets, _ = read_clip(
            args.data_root, clip, args.max_frames, args.input_height
        )
        prediction = predict_same_run(
            model, left, right, targets[0].shape, args.valid_iters
        )
        results[clip] = summarize(prediction, targets)
        print(clip, json.dumps(results[clip]), flush=True)
    macro = {
        metric: float(np.mean([result[metric] for result in results.values()]))
        for metric in ("epe", "bad2")
    }
    payload = {
        "mode": args.mode,
        "checkpoint_sha256": RELEASED_CHECKPOINT_SHA256,
        "clips": results,
        "macro": macro,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))
    print(json.dumps({"macro": macro}), flush=True)


if __name__ == "__main__":
    main()
