"""Zero-training support gate for a sparse PPMStereo disparity posterior.

The probe extracts K local modes from one explicit epipolar correlation volume
and asks whether those modes retain enough oracle support to justify a learned
temporal posterior filter. Ground truth is used only for evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


DISPARITY_SCALE = 128.0
PREREGISTERED_CLIPS = tuple(
    f"d{dataset}k{keyframe}"
    for dataset in (6, 7)
    for keyframe in range(1, 5)
)
RELEASED_CHECKPOINT_SHA256 = (
    "9d2c34e664c490690a53cdc494361ccc8318ea47f43f2c3398c502a30a766738"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ppmstereo_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument(
        "--feature_mode",
        choices=("framewise_s4", "framewise_s8", "official_s16_sst"),
        default="framewise_s8",
    )
    parser.add_argument("--topk", type=int, default=4)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--max_disparity", type=float, default=384.0)
    parser.add_argument("--valid_iters", type=int, default=20)
    parser.add_argument("--nms_radius", type=int, default=1)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model(args: argparse.Namespace) -> torch.nn.Module:
    sys.path.insert(0, str(args.ppmstereo_root))
    import models.core.ppmstereo as ppmstereo_module

    if not hasattr(ppmstereo_module, "flash_attn_func"):
        def flash_attn_func(query, key, value, **kwargs):
            query = query.permute(0, 2, 1, 3)
            key = key.permute(0, 2, 1, 3)
            value = value.permute(0, 2, 1, 3)
            output = F.scaled_dot_product_attention(
                query,
                key,
                value,
                dropout_p=kwargs.get("dropout_p", 0.0),
                is_causal=kwargs.get("causal", False),
                scale=kwargs.get("softmax_scale"),
            )
            return output.permute(0, 2, 1, 3)

        ppmstereo_module.flash_attn_func = flash_attn_func

    model = ppmstereo_module.PPMStereo(
        mixed_precision=True,
        num_frames=5,
        attention_type="self_stereo_temporal_update_time_update_space",
        use_3d_update_block=True,
        different_update_blocks=True,
        use_convex_3d=True,
    )
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    return model.cuda().eval()


def clip_path(root: Path, name: str) -> Path:
    dataset, keyframe = name.lower().split("k")
    dataset_id = int(dataset[1:])
    if dataset_id > 7:
        raise ValueError("datasets8--9 are locked final test data")
    return root / f"dataset_{dataset_id}" / f"keyframe_{int(keyframe)}"


def read_clip(
    root: Path, name: str, frames: int, input_height: int
) -> tuple[torch.Tensor, torch.Tensor, list[np.ndarray], list[str]]:
    data = clip_path(root, name) / "data"
    left_paths = sorted((data / "left_rectified").glob("*.png"))[:frames]
    right_paths = sorted((data / "right_rectified").glob("*.png"))[:frames]
    disparity_paths = sorted((data / "disparity").glob("*.png"))[:frames]
    if len(left_paths) != frames or len(right_paths) != frames or len(disparity_paths) != frames:
        raise RuntimeError(f"Incomplete clip {name}")

    native = cv2.imread(str(left_paths[0]), cv2.IMREAD_COLOR).shape[:2]
    input_width = round(native[1] * input_height / native[0])
    if input_height % 32 or input_width % 32:
        raise ValueError(
            f"PPMStereo input must be divisible by 32, got "
            f"{input_height}x{input_width}"
        )
    views = []
    for paths in (left_paths, right_paths):
        images = []
        for path in paths:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(
                image, (input_width, input_height), interpolation=cv2.INTER_LINEAR
            )
            images.append(torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1))
        views.append(torch.stack(images).float())

    targets = []
    for path in disparity_paths:
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        targets.append(raw.astype(np.float32) / DISPARITY_SCALE)
    return views[0], views[1], targets, [path.name for path in left_paths]


@torch.inference_mode()
def extract_features(
    model: torch.nn.Module,
    left: torch.Tensor,
    right: torch.Tensor,
    feature_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    left = 2.0 * (left.cuda() / 255.0) - 1.0
    right = 2.0 * (right.cuda() / 255.0) - 1.0
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        fmap1, fmap2 = model.fnet([left, right])
        if feature_mode == "framewise_s8":
            factor = 2
            fmap1 = F.avg_pool2d(fmap1, factor, stride=factor)
            fmap2 = F.avg_pool2d(fmap2, factor, stride=factor)
        elif feature_mode == "official_s16_sst":
            fmap1 = F.avg_pool2d(fmap1, 4, stride=4)
            fmap2 = F.avg_pool2d(fmap2, 4, stride=4)
            fmap1, fmap2 = model.forward_sst_block(fmap1, fmap2, T=left.shape[0])
    return F.normalize(fmap1.float(), dim=1), F.normalize(fmap2.float(), dim=1)


@torch.inference_mode()
def sparse_modes(
    left: torch.Tensor,
    right: torch.Tensor,
    topk: int,
    max_disparity_cells: float,
    nms_radius: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return subpixel disparity modes and their cosine scores."""
    frames, _, height, width = left.shape
    modes = torch.empty(frames, topk, height, width, device=left.device)
    weights = torch.empty_like(modes)
    mode_valid = torch.empty_like(modes, dtype=torch.bool)
    x_left = torch.arange(width, device=left.device)[:, None]
    x_right = torch.arange(width, device=left.device)[None, :]
    disparity = x_left - x_right
    valid = (disparity >= 0) & (disparity <= max_disparity_cells)

    for row in range(height):
        score = torch.einsum("tcx,tcy->txy", left[:, :, row], right[:, :, row])
        score = score.masked_fill(~valid[None], -torch.inf)
        local = score == F.max_pool1d(
            score.flatten(0, 1)[:, None], kernel_size=3, stride=1, padding=1
        )[:, 0].unflatten(0, (frames, width))
        remaining = score.masked_fill(~local, -torch.inf)
        values = []
        indices = []
        valid_modes = []
        right_positions = torch.arange(width, device=left.device)
        for _ in range(topk):
            value, index = remaining.max(dim=-1)
            finite = torch.isfinite(value)
            values.append(value)
            indices.append(index)
            valid_modes.append(finite)
            suppress = (
                right_positions[None, None]
                - index[:, :, None]
            ).abs() <= nms_radius
            remaining = remaining.masked_fill(suppress, -torch.inf)
        value = torch.stack(values, dim=-1)
        index = torch.stack(indices, dim=-1)
        finite = torch.stack(valid_modes, dim=-1)

        previous_index = (index - 1).clamp_min(0)
        next_index = (index + 1).clamp_max(width - 1)
        previous = score.gather(-1, previous_index)
        following = score.gather(-1, next_index)
        denominator = previous - 2.0 * value + following
        fit_valid = (
            finite
            & (index > 0)
            & (index < width - 1)
            & torch.isfinite(previous)
            & torch.isfinite(following)
            & (denominator < -1e-6)
        )
        safe_denominator = torch.where(fit_valid, denominator, -torch.ones_like(denominator))
        offset = 0.5 * (previous - following) / safe_denominator
        offset = torch.where(fit_valid, offset.clamp(-0.5, 0.5), 0.0)
        candidate = x_left[:, 0][None, :, None] - (index.float() + offset)
        candidate = candidate.clamp(0.0, max_disparity_cells)
        fitted_value = value - 0.25 * (previous - following) * offset
        fitted_value = torch.where(fit_valid, fitted_value, value)
        modes[:, :, row] = candidate.permute(0, 2, 1)
        weights[:, :, row] = fitted_value.permute(0, 2, 1)
        mode_valid[:, :, row] = finite.permute(0, 2, 1)
    return modes, weights, mode_valid


def summarize(errors: list[np.ndarray]) -> dict[str, float]:
    return {
        "epe": float(np.mean([values.mean() for values in errors])),
        "bad1": float(np.mean([(values > 1.0).mean() for values in errors]) * 100.0),
        "bad2": float(np.mean([(values > 2.0).mean() for values in errors]) * 100.0),
        "pixels": int(sum(values.size for values in errors)),
    }


@torch.inference_mode()
def predict_same_run(
    model: torch.nn.Module,
    left: torch.Tensor,
    right: torch.Tensor,
    native_size: tuple[int, int],
    valid_iters: int,
) -> np.ndarray:
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        prediction, _ = model(
            left[None].cuda(),
            right[None].cuda(),
            iters=valid_iters,
            test_mode=True,
        )
    prediction = prediction[0].abs().float()
    input_width = left.shape[-1]
    prediction = F.interpolate(
        prediction,
        size=native_size,
        mode="bilinear",
        align_corners=False,
    )
    prediction *= native_size[1] / input_width
    return prediction[:, 0].cpu().numpy()


@torch.inference_mode()
def evaluate_clip(
    args: argparse.Namespace, model: torch.nn.Module, name: str
) -> dict[str, dict[str, float]]:
    left, right, targets, frame_ids = read_clip(
        args.data_root, name, args.max_frames, args.input_height
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline_resident = torch.cuda.memory_allocated()
    start = time.perf_counter()
    predictions = predict_same_run(
        model, left, right, targets[0].shape, args.valid_iters
    )
    torch.cuda.synchronize()
    baseline_seconds = time.perf_counter() - start
    baseline_peak = torch.cuda.max_memory_allocated()
    if predictions.shape != (args.max_frames, *targets[0].shape):
        raise RuntimeError(
            f"Prediction/target mismatch: {predictions.shape} versus "
            f"{(args.max_frames, *targets[0].shape)}"
        )
    torch.cuda.reset_peak_memory_stats()
    proposal_resident = torch.cuda.memory_allocated()
    torch.cuda.synchronize()
    start = time.perf_counter()
    fmap1, fmap2 = extract_features(
        model, left, right, args.feature_mode
    )
    native_width = targets[0].shape[1]
    max_cells = args.max_disparity * fmap1.shape[-1] / native_width
    modes, _, mode_valid = sparse_modes(
        fmap1, fmap2, args.topk, max_cells, args.nms_radius
    )
    modes *= native_width / fmap1.shape[-1]
    modes = F.interpolate(
        modes, size=targets[0].shape, mode="nearest"
    ).cpu().numpy()
    mode_valid = F.interpolate(
        mode_valid.float(), size=targets[0].shape, mode="nearest"
    ).bool().cpu().numpy()
    torch.cuda.synchronize()
    proposal_seconds = time.perf_counter() - start
    proposal_peak = torch.cuda.max_memory_allocated()

    oracle_errors = []
    recall_errors = []
    top1_errors = []
    baseline_errors = []
    wrong_top1_correct_alternative = []
    alternative_gain_1px = []
    valid_mode_counts = []
    for frame, target in enumerate(targets):
        prediction = predictions[frame]
        valid = (
            np.isfinite(target)
            & (target > 0)
            & np.isfinite(prediction)
            & (prediction > 0)
        )
        error = np.abs(modes[frame] - target[None])
        error[~mode_valid[frame]] = np.inf
        oracle = error.min(axis=0)
        top1 = error[0]
        oracle_errors.append(oracle[valid])
        recall_errors.append(oracle[valid])
        top1_errors.append(top1[valid])
        baseline = np.abs(prediction - target)[valid]
        baseline_errors.append(baseline)
        wrong_top1_correct_alternative.append(
            (top1[valid] > 2.0) & (oracle[valid] <= 2.0)
        )
        alternative_gain_1px.append(oracle[valid] + 1.0 <= baseline)
        valid_mode_counts.append(mode_valid[frame][:, valid].sum(axis=0))

    result = {
        "baseline": summarize(baseline_errors),
        "score_top1": summarize(top1_errors),
        "oracle": summarize(oracle_errors),
    }
    result["mode_recall"] = {
        "within_1px": float(
            np.mean([(values <= 1.0).mean() for values in recall_errors]) * 100.0
        ),
        "within_2px": float(
            np.mean([(values <= 2.0).mean() for values in recall_errors]) * 100.0
        ),
        "within_4px": float(
            np.mean([(values <= 4.0).mean() for values in recall_errors]) * 100.0
        ),
        "wrong_top1_correct_alternative": float(
            np.mean([values.mean() for values in wrong_top1_correct_alternative])
            * 100.0
        ),
        "alternative_improves_baseline_1px": float(
            np.mean([values.mean() for values in alternative_gain_1px]) * 100.0
        ),
        "mean_valid_modes": float(
            np.mean([values.mean() for values in valid_mode_counts])
        ),
    }
    result["runtime"] = {
        "baseline_seconds": baseline_seconds,
        "proposal_seconds": proposal_seconds,
        "baseline_peak_mib": baseline_peak / (1024 ** 2),
        "baseline_incremental_mib": (baseline_peak - baseline_resident) / (1024 ** 2),
        "proposal_peak_mib": proposal_peak / (1024 ** 2),
        "proposal_incremental_mib": (proposal_peak - proposal_resident) / (1024 ** 2),
    }
    result["frame_ids"] = frame_ids
    return result


def main() -> None:
    args = parse_args()
    if args.topk < 1:
        raise ValueError("topk must be positive")
    if args.max_frames < 5:
        raise ValueError("PPMStereo's top-5 temporal memory requires at least 5 frames")
    if args.nms_radius < 0:
        raise ValueError("nms_radius must be nonnegative")
    if args.input_height <= 0 or args.max_disparity <= 0:
        raise ValueError("input_height and max_disparity must be positive")
    checkpoint_sha256 = file_sha256(args.checkpoint)
    model = load_model(args)
    clips = {}
    for name in args.clips:
        clips[name] = evaluate_clip(args, model, name)
        print(name, json.dumps(clips[name], sort_keys=True), flush=True)

    macro = {}
    for method in ("baseline", "score_top1", "oracle"):
        macro[method] = {
            metric: float(np.mean([clips[name][method][metric] for name in clips]))
            for metric in ("epe", "bad1", "bad2")
        }
    macro["mode_recall"] = {
        metric: float(np.mean([clips[name]["mode_recall"][metric] for name in clips]))
        for metric in (
            "within_1px",
            "within_2px",
            "within_4px",
            "wrong_top1_correct_alternative",
            "alternative_improves_baseline_1px",
            "mean_valid_modes",
        )
    }
    macro["runtime"] = {
        metric: float(np.mean([clips[name]["runtime"][metric] for name in clips]))
        for metric in (
            "baseline_seconds",
            "proposal_seconds",
            "baseline_peak_mib",
            "baseline_incremental_mib",
            "proposal_peak_mib",
            "proposal_incremental_mib",
        )
    }
    thresholds_pass = (
        macro["oracle"]["epe"] <= 0.75 * macro["baseline"]["epe"]
        and macro["mode_recall"]["wrong_top1_correct_alternative"] >= 10.0
    )
    eligible_for_promotion = (
        args.feature_mode in {"framewise_s4", "framewise_s8"}
        and args.topk == 4
        and args.nms_radius == 1
        and args.input_height == 512
        and args.max_frames == 20
        and args.max_disparity == 384.0
        and args.valid_iters == 20
        and tuple(args.clips) == PREREGISTERED_CLIPS
        and checkpoint_sha256 == RELEASED_CHECKPOINT_SHA256
    )
    route_closed_by_preregistered_run = True
    promotion_pass = (
        thresholds_pass
        and eligible_for_promotion
        and not route_closed_by_preregistered_run
    )
    payload = {
        "config": {
            "feature_mode": args.feature_mode,
            "causal_observation": args.feature_mode != "official_s16_sst",
            "topk": args.topk,
            "max_disparity": args.max_disparity,
            "nms_radius": args.nms_radius,
            "valid_iters": args.valid_iters,
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_bytes": args.checkpoint.stat().st_size,
            "checkpoint_sha256": checkpoint_sha256,
        },
        "promotion": {
            "pass": promotion_pass,
            "thresholds_pass": thresholds_pass,
            "eligible_for_promotion": eligible_for_promotion,
            "route_closed_by_preregistered_run": route_closed_by_preregistered_run,
            "oracle_epe_ratio_threshold": 0.75,
            "wrong_top1_correct_alternative_threshold_percent": 10.0,
            "next_gate": (
                "Gate 0b causal mode survival"
                if promotion_pass
                else "DIAGNOSTIC_ONLY"
                if thresholds_pass and not route_closed_by_preregistered_run
                else "STOP"
            ),
        },
        "clips": clips,
        "macro": macro,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(macro, indent=2), flush=True)


if __name__ == "__main__":
    main()
