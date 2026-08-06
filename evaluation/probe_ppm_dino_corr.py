"""Inject a calibrated RGB-DINO epipolar residual into PPMStereo correlation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from probe_ppm_sparse_posterior import load_model, predict_same_run, read_clip
from probe_nfee_margin import load_model as load_pps_model


AUXILIARY = None


def summarize(errors: list[np.ndarray]) -> dict[str, float]:
    return {
        "epe": float(np.mean([error.mean() for error in errors])),
        "bad1": float(np.mean([(error > 1).mean() for error in errors]) * 100.0),
        "bad2": float(np.mean([(error > 2).mean() for error in errors]) * 100.0),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ppmstereo_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ppsnet_root", type=Path, required=True)
    parser.add_argument("--pps_checkpoint", type=Path, required=True)
    parser.add_argument("--projection", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--beta", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=5)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--valid_iters", type=int, default=20)
    return parser.parse_args()


class DINOFeatureWrapper(nn.Module):
    def __init__(self, base: nn.Module, encoder: nn.Module, projection: nn.Linear):
        super().__init__()
        self.base = base
        self.encoder = encoder
        self.projection = projection

    def forward(self, images):
        global AUXILIARY
        output = self.base(images)
        count = images[0].shape[0]
        rgb = torch.cat(images, dim=0).float().add(1.0).mul(0.5)
        rgb = F.interpolate(rgb, size=(518, 518), mode="bilinear", align_corners=False)
        tokens = self.encoder.get_intermediate_layers(
            rgb, 4, return_class_token=True
        )[0][0]
        tokens = F.normalize(self.projection(tokens.float()), dim=-1)
        grid = tokens.reshape(2 * count, 37, 37, -1).permute(0, 3, 1, 2)
        AUXILIARY = (grid[:count], grid[count:])
        return output


def install_correlation(beta: float) -> None:
    from models.core.corr import CorrBlock1D

    original = CorrBlock1D.corr

    def fused(fmap1: torch.Tensor, fmap2: torch.Tensor) -> torch.Tensor:
        raw = original(fmap1, fmap2).float()
        left, right = AUXILIARY
        left = F.interpolate(left, size=fmap1.shape[-2:], mode="bilinear", align_corners=False)
        right = F.interpolate(right, size=fmap2.shape[-2:], mode="bilinear", align_corners=False)
        auxiliary = torch.einsum("aijk,aijh->ajkh", left, right)
        auxiliary = auxiliary[:, :, :, None, :]
        auxiliary = auxiliary - auxiliary.mean(dim=-1, keepdim=True)
        auxiliary = auxiliary * (
            raw.std(dim=-1, keepdim=True).clamp_min(1e-4)
            / auxiliary.std(dim=-1, keepdim=True).clamp_min(1e-4)
        )
        return raw + beta * auxiliary

    CorrBlock1D.corr = staticmethod(fused)


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if any(int(clip[1]) > 7 for clip in args.clips):
        raise ValueError("datasets8--9 are locked final tests")
    sys.path.insert(0, str(args.ppmstereo_root))
    model = load_model(args)
    pps = load_pps_model(args.ppsnet_root, args.pps_checkpoint)
    encoder = pps.pretrained
    del pps
    projection = nn.Linear(384, 64, bias=False).cuda().eval()
    state = torch.load(args.projection, map_location="cpu", weights_only=True)
    projection.load_state_dict({"weight": state["linear.weight"]}, strict=True)
    model.fnet = DINOFeatureWrapper(model.fnet, encoder, projection)
    install_correlation(args.beta)

    results = {}
    for clip in args.clips:
        left, right, targets, _ = read_clip(
            args.data_root, clip, args.max_frames, args.input_height
        )
        prediction = predict_same_run(
            model, left, right, targets[0].shape, args.valid_iters
        )
        errors = []
        for frame, target in enumerate(targets):
            valid = (target > 0) & np.isfinite(prediction[frame]) & (prediction[frame] > 0)
            errors.append(np.abs(prediction[frame] - target)[valid])
        results[clip] = summarize(errors)
        print(clip, json.dumps(results[clip]), flush=True)
    macro = {
        key: float(np.mean([row[key] for row in results.values()]))
        for key in ("epe", "bad1", "bad2")
    }
    payload = {"beta": args.beta, "macro": macro, "clips": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"macro": macro}), flush=True)


if __name__ == "__main__":
    main()
