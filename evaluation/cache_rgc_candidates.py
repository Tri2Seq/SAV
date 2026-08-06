"""Cache the fixed anchor-plus-counterfactual state for RGC pilots.

The released PPMStereo checkpoint is run once per clip. Its disparity is the
anchor; three alternatives are selected from current-pair framewise epipolar
energy. No ground truth participates in candidate construction.
"""

from __future__ import annotations

import argparse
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
    sparse_modes,
)


@torch.inference_mode()
def predict_with_same_forward_features(
    model: torch.nn.Module,
    left: torch.Tensor,
    right: torch.Tensor,
    native_size: tuple[int, int],
    valid_iters: int,
) -> tuple[np.ndarray, torch.Tensor, torch.Tensor]:
    captured = {}

    def capture_fnet(_module, _inputs, output):
        captured["left"] = output[0].detach().float()
        captured["right"] = output[1].detach().float()

    handle = model.fnet.register_forward_hook(capture_fnet)
    try:
        prediction = predict_same_run(
            model, left, right, native_size, valid_iters
        )
    finally:
        handle.remove()
    if set(captured) != {"left", "right"}:
        raise RuntimeError("PPMStereo fnet features were not captured")
    return (
        prediction,
        F.normalize(captured["left"], dim=1),
        F.normalize(captured["right"], dim=1),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ppmstereo_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--valid_iters", type=int, default=20)
    parser.add_argument("--max_disparity", type=float, default=384.0)
    parser.add_argument("--counterfactuals", type=int, default=3)
    return parser.parse_args()


@torch.inference_mode()
def candidate_energy(
    left: torch.Tensor,
    right: torch.Tensor,
    candidate_native: torch.Tensor,
    native_width: int,
) -> torch.Tensor:
    frames, candidates, height, width = candidate_native.shape
    yy, xx = torch.meshgrid(
        torch.arange(height, device=left.device),
        torch.arange(width, device=left.device),
        indexing="ij",
    )
    disparity = candidate_native * (width / native_width)
    right_x = xx[None, None].float() - disparity
    grid_y = yy[None, None].float().expand(frames, candidates, -1, -1)
    grid = torch.stack(
        (
            2.0 * right_x / max(width - 1, 1) - 1.0,
            2.0 * grid_y / max(height - 1, 1) - 1.0,
        ),
        dim=-1,
    )
    sampled = F.grid_sample(
        right[:, None].expand(-1, candidates, -1, -1, -1).flatten(0, 1),
        grid.flatten(0, 1),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).unflatten(0, (frames, candidates))
    return (left[:, None] * sampled).sum(dim=2)


@torch.inference_mode()
def match_at_coordinates(
    source_feature: torch.Tensor,
    target_feature: torch.Tensor,
    source_x: torch.Tensor,
    source_y: torch.Tensor,
    base_dx: torch.Tensor,
    base_dy: torch.Tensor,
    radius: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Match source descriptors into the next frame around a fixed base motion."""
    frames, candidates, height, width = source_x.shape

    def sample(feature: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        grid = torch.stack(
            (
                2.0 * x / max(width - 1, 1) - 1.0,
                2.0 * y / max(height - 1, 1) - 1.0,
            ),
            dim=-1,
        )
        return F.grid_sample(
            feature[:, None]
            .expand(-1, candidates, -1, -1, -1)
            .flatten(0, 1),
            grid.flatten(0, 1),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).unflatten(0, (frames, candidates))

    source = sample(source_feature, source_x, source_y)
    scores = []
    offsets = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            target_x = source_x + base_dx + dx
            target_y = source_y + base_dy + dy
            target = sample(target_feature, target_x, target_y)
            scores.append((source * target).sum(dim=2))
            offsets.append((dx, dy))
    score = torch.stack(scores, dim=2)
    best_score, best = score.max(dim=2)
    offset_table = source_x.new_tensor(offsets)
    residual_dx = offset_table[best, 0]
    residual_dy = offset_table[best, 1]
    dx = base_dx + residual_dx
    dy = base_dy + residual_dy
    target_x = source_x + dx
    target_y = source_y + dy
    valid = (
        (source_x >= 0)
        & (source_x <= width - 1)
        & (source_y >= 0)
        & (source_y <= height - 1)
        & (target_x >= 0)
        & (target_x <= width - 1)
        & (target_y >= 0)
        & (target_y <= height - 1)
    )
    return dx, dy, best_score, valid


@torch.inference_mode()
def stereo_temporal_transport(
    left: torch.Tensor,
    right: torch.Tensor,
    candidates_native: torch.Tensor,
    candidate_valid: torch.Tensor,
    native_width: int,
) -> dict[str, torch.Tensor]:
    frames, candidates, height, width = candidates_native.shape
    yy, xx = torch.meshgrid(
        torch.arange(height, device=left.device),
        torch.arange(width, device=left.device),
        indexing="ij",
    )
    regular_x = xx[None, None].float().expand(frames - 1, 1, -1, -1)
    regular_y = yy[None, None].float().expand_as(regular_x)
    zeros = torch.zeros_like(regular_x)
    left_dx, left_dy, left_score, left_valid = match_at_coordinates(
        left[:-1], left[1:], regular_x, regular_y, zeros, zeros
    )

    disparity_cells = candidates_native[:-1] * (width / native_width)
    right_x = xx[None, None].float() - disparity_cells
    right_y = yy[None, None].float().expand_as(right_x)
    right_dx, right_dy, right_score, right_valid = match_at_coordinates(
        right[:-1],
        right[1:],
        right_x,
        right_y,
        left_dx.expand(-1, candidates, -1, -1),
        left_dy.expand(-1, candidates, -1, -1),
    )
    transported = candidates_native[:-1] + (
        left_dx.expand_as(right_dx) - right_dx
    ) * (native_width / width)
    valid = (
        candidate_valid[:-1]
        & left_valid.expand(-1, candidates, -1, -1)
        & right_valid
        & torch.isfinite(transported)
        & (transported > 0)
    )
    return {
        "transported_candidate_native_px": transported,
        "transport_valid": valid,
        "left_match_score": left_score[:, 0],
        "right_match_score": right_score,
        "left_dx_cells": left_dx[:, 0],
        "left_dy_cells": left_dy[:, 0],
        "right_dx_cells": right_dx,
        "right_dy_cells": right_dy,
    }


@torch.inference_mode()
def select_counterfactuals(
    raw_modes: torch.Tensor,
    raw_valid: torch.Tensor,
    anchor: torch.Tensor,
    native_per_cell: float,
    count: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    eligible = raw_valid & (
        (raw_modes - anchor[:, None]).abs() > native_per_cell
    )
    selected = []
    selected_valid = []
    for _ in range(count):
        valid = eligible.any(dim=1)
        index = eligible.float().argmax(dim=1, keepdim=True)
        mode = raw_modes.gather(1, index)[:, 0]
        selected.append(mode)
        selected_valid.append(valid)
        eligible.scatter_(1, index, False)
        eligible &= (
            raw_modes - mode[:, None]
        ).abs() > native_per_cell
    return torch.stack(selected, dim=1), torch.stack(selected_valid, dim=1)


def matched_metrics(
    prediction: np.ndarray,
    candidates: torch.Tensor,
    candidate_valid: torch.Tensor,
    targets: list[np.ndarray],
) -> dict[str, dict[str, float]]:
    native_size = targets[0].shape
    alternative = F.interpolate(
        candidates[:, 1:], size=native_size, mode="nearest"
    ).cpu().numpy()
    alternative_valid = F.interpolate(
        candidate_valid[:, 1:].float(), size=native_size, mode="nearest"
    ).bool().cpu().numpy()
    baseline_frames = []
    oracle_frames = []
    recoverable_frames = []
    for frame, target in enumerate(targets):
        valid = (
            np.isfinite(target)
            & (target > 0)
            & np.isfinite(prediction[frame])
            & (prediction[frame] > 0)
        )
        baseline = np.abs(prediction[frame] - target)
        alternative_error = np.abs(alternative[frame] - target[None])
        alternative_error[~alternative_valid[frame]] = np.inf
        oracle = np.minimum(baseline, alternative_error.min(axis=0))
        baseline_frames.append(baseline[valid])
        oracle_frames.append(oracle[valid])
        recoverable_frames.append(
            ((baseline > 2.0) & (oracle <= 2.0))[valid].mean()
        )

    def summarize(frames: list[np.ndarray]) -> dict[str, float]:
        return {
            "epe": float(np.mean([values.mean() for values in frames])),
            "bad2": float(
                np.mean([(values > 2.0).mean() for values in frames]) * 100.0
            ),
        }

    return {
        "anchor": summarize(baseline_frames),
        f"anchor_plus_{candidates.shape[1] - 1}_oracle": summarize(oracle_frames),
        "recoverable_percent": float(np.mean(recoverable_frames) * 100.0),
    }


@torch.inference_mode()
def cache_clip(
    args: argparse.Namespace,
    model: torch.nn.Module,
    clip: str,
    checkpoint_sha256: str,
) -> None:
    left, right, targets, frame_ids = read_clip(
        args.data_root, clip, args.max_frames, args.input_height
    )
    native_size = targets[0].shape
    prediction, fmap1, fmap2 = predict_with_same_forward_features(
        model, left, right, native_size, args.valid_iters
    )
    feature_size = fmap1.shape[-2:]
    native_width = native_size[1]

    raw_modes, _, raw_valid = sparse_modes(
        fmap1,
        fmap2,
        topk=max(8, args.counterfactuals),
        max_disparity_cells=args.max_disparity * feature_size[1] / native_width,
        nms_radius=1,
    )
    raw_modes *= native_width / feature_size[1]

    anchor = F.interpolate(
        torch.from_numpy(prediction).cuda()[:, None],
        size=feature_size,
        mode="bilinear",
        align_corners=False,
    )[:, 0]
    alternatives, alternative_valid = select_counterfactuals(
        raw_modes,
        raw_valid,
        anchor,
        native_per_cell=native_width / feature_size[1],
        count=args.counterfactuals,
    )
    candidates = torch.cat((anchor[:, None], alternatives), dim=1)
    candidate_valid = torch.cat(
        (
            torch.isfinite(anchor[:, None]) & (anchor[:, None] > 0),
            alternative_valid,
        ),
        dim=1,
    )
    energy = candidate_energy(fmap1, fmap2, candidates, native_width)
    transport = stereo_temporal_transport(
        fmap1, fmap2, candidates, candidate_valid, native_width
    )
    reverse_transport = stereo_temporal_transport(
        fmap1.flip(0),
        fmap2.flip(0),
        candidates.flip(0),
        candidate_valid.flip(0),
        native_width,
    )

    target = torch.from_numpy(np.stack(targets)).cuda()
    target = F.interpolate(
        target[:, None], size=feature_size, mode="nearest"
    )[:, 0]
    target_valid = torch.isfinite(target) & (target > 0)
    metrics = matched_metrics(
        prediction, candidates, candidate_valid, targets
    )

    payload = {
        "clip": clip,
        "frame_ids": frame_ids,
        "checkpoint_sha256": checkpoint_sha256,
        "input_height": args.input_height,
        "valid_iters": args.valid_iters,
        "native_size": tuple(native_size),
        "feature_size": tuple(feature_size),
        "candidates_native_px": candidates.cpu().half(),
        "candidate_valid": candidate_valid.cpu(),
        "observation_energy": energy.cpu().half(),
        "anchor_native_px": anchor.cpu().half(),
        "anchor_full_native_px": torch.from_numpy(prediction).half(),
        "target_native_px": target.cpu().half(),
        "target_valid": target_valid.cpu(),
        "matched_metrics": metrics,
    }
    payload.update({key: value.cpu().half() if value.dtype.is_floating_point else value.cpu()
                    for key, value in transport.items()})
    payload.update({
        f"backward_{key}": (
            value.flip(0).cpu().half()
            if value.dtype.is_floating_point
            else value.flip(0).cpu()
        )
        for key, value in reverse_transport.items()
    })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"{clip}.pt"
    torch.save(payload, output)
    print(
        f"{clip}: {output} ({output.stat().st_size / (1024 ** 2):.1f} MiB) "
        f"anchor={metrics['anchor']['epe']:.4f} "
        f"oracle={metrics[f'anchor_plus_{args.counterfactuals}_oracle']['epe']:.4f}",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    if args.max_frames != 20 or args.valid_iters != 20 or args.input_height != 512:
        raise ValueError("RGC cache is frozen to T=20, iters=20, input_height=512")
    if args.counterfactuals < 1:
        raise ValueError("--counterfactuals must be positive")
    checkpoint_sha256 = file_sha256(args.checkpoint)
    if checkpoint_sha256 != RELEASED_CHECKPOINT_SHA256:
        raise ValueError("RGC cache requires the released PPMStereo checkpoint")
    model = load_model(args)
    for clip in args.clips:
        cache_clip(args, model, clip, checkpoint_sha256)


if __name__ == "__main__":
    main()
