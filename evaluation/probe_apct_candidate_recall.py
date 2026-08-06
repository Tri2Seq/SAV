"""Measure whether frozen SAV features contain useful disparity alternatives.

This is the first stop/go gate for ambiguity-preserving transport.  Around an
existing SAV prediction, it scores a fixed disparity-offset bank with the same
VDA+fnet features used by SAV.  It then reports the best achievable error when
only the top-K scored candidates survive.  No candidate is selected with GT;
GT is used only to measure top-K coverage.

The probe is deliberately restricted to the EndoDAV SCARED validation clips.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


SCARED_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared_processed"
)
SCARED_DISPARITY_SCALE = 128.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--clip", required=True, help="For example d3_k3")
    parser.add_argument("--offset_radius", type=int, default=12)
    parser.add_argument("--offset_step", type=int, default=1)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_checkpoint(model: torch.nn.Module, path: Path) -> None:
    state = torch.load(path, map_location="cpu", weights_only=False)
    state = state.get("model", state)
    state = state.get("state_dict", state)
    if next(iter(state)).startswith("module."):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)


def load_images(
    keyframe_dir: Path, frames: int, height: int, width: int
) -> tuple[torch.Tensor, torch.Tensor]:
    left_paths = sorted((keyframe_dir / "data/left_rectified").glob("*.png"))
    right_paths = sorted((keyframe_dir / "data/right_rectified").glob("*.png"))
    if min(len(left_paths), len(right_paths)) < frames:
        raise RuntimeError(f"Incomplete clip: {keyframe_dir}")

    views = []
    for paths in (left_paths[:frames], right_paths[:frames]):
        images = []
        for path in paths:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise IOError(path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(
                image, (width, height), interpolation=cv2.INTER_AREA
            )
            images.append(
                torch.from_numpy(np.ascontiguousarray(image))
                .permute(2, 0, 1)
                .float()
            )
        views.append(torch.stack(images))
    return views[0], views[1]


@torch.inference_mode()
def extract_features(
    model: torch.nn.Module, left: torch.Tensor, right: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    images = torch.stack((left, right), dim=1).cuda() / 255.0
    mean = images.new_tensor([0.485, 0.456, 0.406])[None, None, :, None, None]
    std = images.new_tensor([0.229, 0.224, 0.225])[None, None, :, None, None]
    images = (images - mean) / std

    outputs = []
    for view in range(2):
        video = images[:, view][None]
        depth = model.depthnet(video)
        frame = model.fnet(video.flatten(0, 1)).unflatten(
            0, (1, video.shape[1])
        )
        outputs.append(torch.cat((depth, frame), dim=2)[0].float())
    return outputs[0], outputs[1]


@torch.inference_mode()
def candidate_scores(
    left: torch.Tensor,
    right: torch.Tensor,
    center_full: torch.Tensor,
    offsets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    frames, _, height, width = left.shape
    image_height, image_width = center_full.shape[-2:]
    center = F.interpolate(
        center_full[:, None],
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )[:, 0] * (width / image_width)

    yy, xx = torch.meshgrid(
        torch.arange(height, device=left.device),
        torch.arange(width, device=left.device),
        indexing="ij",
    )
    x = xx[None, None].float() - center[:, None]
    x = x - offsets[None, :, None, None] * (width / image_width)
    y = yy[None, None].float().expand(frames, offsets.numel(), -1, -1)
    grid = torch.stack(
        (
            2 * x / max(width - 1, 1) - 1,
            2 * y / max(height - 1, 1) - 1,
        ),
        dim=-1,
    )
    sampled = F.grid_sample(
        right[:, None].expand(-1, offsets.numel(), -1, -1, -1).flatten(0, 1),
        grid.flatten(0, 1),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).unflatten(0, (frames, offsets.numel()))
    raw = (left[:, None] * sampled).sum(dim=2)
    normalized = (
        F.normalize(left, dim=1)[:, None]
        * F.normalize(sampled, dim=2)
    ).sum(dim=2)
    return raw, normalized


@torch.inference_mode()
def residual_persistence(
    features: torch.Tensor,
    center_full: torch.Tensor,
    ground_truth_full: torch.Tensor,
    valid_full: torch.Tensor,
    temperature: float = 0.1,
) -> dict:
    """Test the anchor-relative transition premise on fixed local tracks."""
    frames, _, height, width = features.shape
    full_width = center_full.shape[-1]
    scale = width / full_width
    center = F.interpolate(
        center_full[:, None], (height, width), mode="bilinear",
        align_corners=False,
    )[:, 0] * scale
    ground_truth = F.interpolate(
        ground_truth_full[:, None], (height, width), mode="nearest"
    )[:, 0] * scale
    valid = F.interpolate(
        valid_full[:, None].float(), (height, width), mode="nearest"
    )[:, 0].bool()
    residual = ground_truth - center

    normalized = F.normalize(features, dim=1)
    offsets = [
        (dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
    ]
    yy, xx = torch.meshgrid(
        torch.arange(height, device=features.device),
        torch.arange(width, device=features.device),
        indexing="ij",
    )
    grids = []
    for dx, dy in offsets:
        grids.append(torch.stack(
            (
                2 * (xx + dx) / max(width - 1, 1) - 1,
                2 * (yy + dy) / max(height - 1, 1) - 1,
            ),
            dim=-1,
        ))
    grid = torch.stack(grids)[None].expand(frames - 1, -1, -1, -1, -1)

    def sample_previous(tensor: torch.Tensor, mode: str) -> torch.Tensor:
        channels = tensor.shape[1]
        source = tensor[:-1, None].expand(
            -1, len(offsets), -1, -1, -1
        ).flatten(0, 1)
        return F.grid_sample(
            source,
            grid.flatten(0, 1),
            mode=mode,
            padding_mode="zeros",
            align_corners=True,
        ).unflatten(0, (frames - 1, len(offsets))).reshape(
            frames - 1, len(offsets), channels, height, width
        )

    previous_feature = sample_previous(normalized, "bilinear")
    score = (
        normalized[1:, None] * previous_feature
    ).sum(dim=2)
    probability = (score / temperature).softmax(dim=1)
    best = score.argmax(dim=1, keepdim=True)

    previous_gt = sample_previous(ground_truth[:, None], "bilinear")[:, :, 0]
    previous_residual = sample_previous(
        residual[:, None], "bilinear"
    )[:, :, 0]
    previous_valid = sample_previous(
        valid[:, None].float(), "nearest"
    )[:, :, 0] > 0.5
    selected_gt = torch.gather(previous_gt, 1, best)[:, 0]
    selected_residual = torch.gather(previous_residual, 1, best)[:, 0]
    selected_valid = torch.gather(previous_valid, 1, best)[:, 0]

    mask = valid[1:] & selected_valid
    confidence = probability.max(dim=1).values
    full_scale = 1 / scale

    def metrics(current_mask: torch.Tensor) -> dict:
        anchor_error = (center[1:] - ground_truth[1:]).abs()[current_mask]
        raw_error = (selected_gt - ground_truth[1:]).abs()[current_mask]
        residual_error = (
            center[1:] + selected_residual - ground_truth[1:]
        ).abs()[current_mask]
        identity_valid = current_mask & valid[:-1]
        identity_error = (
            center[1:] + residual[:-1] - ground_truth[1:]
        ).abs()[identity_valid]
        oracle_candidates = (
            center[1:, None] + previous_residual - ground_truth[1:, None]
        ).abs().masked_fill(~previous_valid, torch.inf)
        oracle_error = oracle_candidates.min(dim=1).values[current_mask]
        current_residual = residual[1:][current_mask]
        transported_residual = selected_residual[current_mask]
        correlation = torch.corrcoef(torch.stack(
            (current_residual, transported_residual)
        ))[0, 1]
        return {
            "pixels": int(current_mask.sum()),
            "anchor_epe": float(anchor_error.mean() * full_scale),
            "raw_disparity_track_epe": float(raw_error.mean() * full_scale),
            "identity_residual_track_epe": float(
                identity_error.mean() * full_scale
            ),
            "identity_pixels": int(identity_valid.sum()),
            "feature_track_residual_epe": float(
                residual_error.mean() * full_scale
            ),
            "oracle_local_residual_epe": float(
                oracle_error.mean() * full_scale
            ),
            "residual_track_correlation": float(correlation),
        }

    result = {"all": metrics(mask)}
    threshold = torch.quantile(confidence[mask], 0.75)
    result["top_confidence_quartile"] = metrics(
        mask & (confidence >= threshold)
    )
    result["confidence_q75"] = float(threshold)
    return result


@torch.inference_mode()
def oracle_previous_loop_ranking(
    left: torch.Tensor,
    right: torch.Tensor,
    center_full: torch.Tensor,
    ground_truth_full: torch.Tensor,
    valid_full: torch.Tensor,
    offsets: torch.Tensor,
    stereo_scores: torch.Tensor,
    retained_k: int = 16,
) -> dict:
    """Test whether a stereo-temporal feature loop can rank current modes.

    The previous right location uses previous-frame GT, so this is a transition
    viability oracle, not an implementable result.
    """
    frames, _, height, width = left.shape
    full_width = center_full.shape[-1]
    scale = width / full_width
    center = F.interpolate(
        center_full[:, None], (height, width), mode="bilinear",
        align_corners=False,
    )[:, 0] * scale
    ground_truth = F.interpolate(
        ground_truth_full[:, None], (height, width), mode="nearest"
    )[:, 0] * scale
    valid = F.interpolate(
        valid_full[:, None].float(), (height, width), mode="nearest"
    )[:, 0] > 0.5
    left = F.normalize(left, dim=1)
    right = F.normalize(right, dim=1)

    yy, xx = torch.meshgrid(
        torch.arange(height, device=left.device),
        torch.arange(width, device=left.device),
        indexing="ij",
    )
    local_offsets = torch.tensor(
        [(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)],
        device=left.device,
    )
    local_grids = []
    for dx, dy in local_offsets.tolist():
        local_grids.append(torch.stack(
            (
                2 * (xx + dx) / max(width - 1, 1) - 1,
                2 * (yy + dy) / max(height - 1, 1) - 1,
            ),
            dim=-1,
        ))
    local_grid = torch.stack(local_grids)[None].expand(
        frames - 1, -1, -1, -1, -1
    )

    def sample_local(tensor: torch.Tensor, mode: str) -> torch.Tensor:
        channels = tensor.shape[1]
        source = tensor[:-1, None].expand(
            -1, 9, -1, -1, -1
        ).flatten(0, 1)
        return F.grid_sample(
            source, local_grid.flatten(0, 1), mode=mode,
            padding_mode="zeros", align_corners=True,
        ).unflatten(0, (frames - 1, 9)).reshape(
            frames - 1, 9, channels, height, width
        )

    previous_left = sample_local(left, "bilinear")
    left_score = (left[1:, None] * previous_left).sum(dim=2)
    best_motion = left_score.argmax(dim=1, keepdim=True)
    previous_gt_bank = sample_local(ground_truth[:, None], "bilinear")[:, :, 0]
    previous_valid_bank = sample_local(
        valid[:, None].float(), "nearest"
    )[:, :, 0] > 0.5
    previous_gt = torch.gather(
        previous_gt_bank, 1, best_motion
    )[:, 0]
    previous_valid = torch.gather(
        previous_valid_bank, 1, best_motion
    )[:, 0]
    dx = local_offsets[:, 0][None, :, None, None].expand_as(left_score)
    dy = local_offsets[:, 1][None, :, None, None].expand_as(left_score)
    selected_dx = torch.gather(dx, 1, best_motion)[:, 0]
    selected_dy = torch.gather(dy, 1, best_motion)[:, 0]

    previous_right_grid = torch.stack(
        (
            2 * (xx[None] + selected_dx - previous_gt)
            / max(width - 1, 1) - 1,
            2 * (yy[None] + selected_dy) / max(height - 1, 1) - 1,
        ),
        dim=-1,
    )
    previous_right = F.grid_sample(
        right[:-1], previous_right_grid, mode="bilinear",
        padding_mode="zeros", align_corners=True,
    )

    candidate_disparity = (
        center[1:, None]
        + offsets[None, :, None, None] * scale
    )
    current_right_grid = torch.stack(
        (
            2 * (xx[None, None] - candidate_disparity)
            / max(width - 1, 1) - 1,
            (
                2 * yy[None, None] / max(height - 1, 1) - 1
            ).expand_as(candidate_disparity),
        ),
        dim=-1,
    )
    current_right = F.grid_sample(
        right[1:, None].expand(
            -1, offsets.numel(), -1, -1, -1
        ).flatten(0, 1),
        current_right_grid.flatten(0, 1),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).unflatten(0, (frames - 1, offsets.numel()))
    loop_score = (
        current_right * previous_right[:, None]
    ).sum(dim=2)

    zero_index = int(offsets.abs().argmin())
    ranked = stereo_scores[1:].argsort(dim=1, descending=True)
    rank_order = torch.arange(
        ranked.shape[1], device=ranked.device
    )[None, :, None, None].expand_as(ranked)
    alternative_positions = rank_order.masked_fill(
        ranked == zero_index, ranked.shape[1]
    ).argsort(dim=1)[:, : retained_k - 1]
    alternatives = torch.gather(ranked, 1, alternative_positions)
    anchor = torch.full_like(alternatives[:, :1], zero_index)
    retained = torch.cat((anchor, alternatives), dim=1)
    retained_loop = torch.gather(loop_score, 1, retained)
    loop_choice = torch.gather(
        retained, 1, retained_loop.argmax(dim=1, keepdim=True)
    )
    stereo_choice = stereo_scores[1:].argmax(dim=1, keepdim=True)

    valid_current = valid[1:] & previous_valid
    valid_current &= previous_right_grid[..., 0].abs() <= 1
    valid_current &= (current_right_grid[..., 0].abs() <= 1).all(dim=1)
    candidate_error = (
        candidate_disparity - ground_truth[1:, None]
    ).abs()
    full_scale = 1 / scale

    def selected_metrics(index: torch.Tensor) -> dict:
        error = torch.gather(candidate_error, 1, index)[:, 0][valid_current]
        return {
            "epe": float(error.mean() * full_scale),
            "bad2": float((error * full_scale > 2).float().mean() * 100),
        }

    return {
        "pixels": int(valid_current.sum()),
        "anchor": selected_metrics(
            torch.full_like(loop_choice, zero_index)
        ),
        "per_frame_stereo_top1": selected_metrics(stereo_choice),
        "oracle_previous_loop_top1": selected_metrics(loop_choice),
    }


def summarize(
    scores: torch.Tensor,
    center: torch.Tensor,
    ground_truth: torch.Tensor,
    valid: torch.Tensor,
    offsets: torch.Tensor,
) -> dict:
    feature_height, feature_width = scores.shape[-2:]
    full_height, full_width = center.shape[-2:]
    scores = F.interpolate(
        scores,
        size=(full_height, full_width),
        mode="bilinear",
        align_corners=False,
    )
    candidates = center[:, None] + offsets[None, :, None, None]
    valid = (
        valid
        & torch.isfinite(center)
        & (center > 0)
        & (ground_truth > 0)
        & (ground_truth < full_width)
    )
    base_error = (center - ground_truth).abs()[valid]
    ranked = scores.argsort(dim=1, descending=True)
    zero_index = int(torch.argmin(offsets.abs()))

    result = {
        "pixels": int(valid.sum()),
        "base_epe": float(base_error.mean()),
        "base_bad2": float((base_error > 2).float().mean() * 100),
        "candidate_range_oracle_epe": float(
            (candidates - ground_truth[:, None]).abs().min(dim=1).values[valid].mean()
        ),
        "feature_shape": [feature_height, feature_width],
    }
    for k in (1, 2, 4, 8, 16):
        if k > offsets.numel():
            continue
        indices = ranked[:, :k]
        top = torch.gather(candidates, 1, indices)
        error = (top - ground_truth[:, None]).abs().min(dim=1).values[valid]
        result[f"top{k}_oracle_epe"] = float(error.mean())
        result[f"top{k}_recall_1px"] = float((error <= 1).float().mean() * 100)
        result[f"top{k}_recall_2px"] = float((error <= 2).float().mean() * 100)
        hard = base_error > 2
        result[f"top{k}_hard_oracle_epe"] = float(error[hard].mean())

        # APCT must never discard the already strong SAV estimate.  The
        # deployable candidate set therefore contains the zero-offset anchor
        # plus K-1 counterfactual feature peaks.
        if k == 1:
            anchored = candidates[:, zero_index : zero_index + 1]
        else:
            rank_order = torch.arange(
                ranked.shape[1], device=ranked.device
            )[None, :, None, None].expand_as(ranked)
            alternative_positions = rank_order.masked_fill(
                ranked == zero_index, ranked.shape[1]
            ).argsort(dim=1)[:, : k - 1]
            ranked_without_anchor = torch.gather(
                ranked, 1, alternative_positions
            )
            anchor = torch.full_like(
                ranked_without_anchor[:, :1], zero_index
            )
            anchored_indices = torch.cat((anchor, ranked_without_anchor), dim=1)
            anchored = torch.gather(candidates, 1, anchored_indices)
        anchored_error = (
            anchored - ground_truth[:, None]
        ).abs().min(dim=1).values[valid]
        result[f"anchored_top{k}_oracle_epe"] = float(anchored_error.mean())
        result[f"anchored_top{k}_recall_2px"] = float(
            (anchored_error <= 2).float().mean() * 100
        )
        result[f"anchored_top{k}_hard_oracle_epe"] = float(
            anchored_error[hard].mean()
        )
    return result


def main() -> None:
    args = parse_args()
    match = re.fullmatch(r"d(\d+)_k(\d+)", args.clip)
    if match is None:
        raise ValueError("--clip must have form d3_k3")
    dataset_id, keyframe_id = map(int, match.groups())
    keyframe_dir = (
        SCARED_ROOT / f"dataset_{dataset_id}" / f"keyframe_{keyframe_id}"
    )

    cache = np.load(args.cache_dir / f"{args.clip}.npz")
    frames = min(args.max_frames, cache["primary"].shape[0])
    center = torch.from_numpy(cache["primary"][:frames]).cuda().float()
    ground_truth = torch.from_numpy(cache["ground_truth"][:frames]).cuda().float()
    valid = torch.from_numpy(cache["valid"][:frames]).cuda().bool()
    height, width = center.shape[-2:]
    left, right = load_images(keyframe_dir, frames, height, width)

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from stereoanyvideo.models.core.stereoanyvideo import StereoAnyVideo

    model = StereoAnyVideo(mixed_precision=False)
    load_checkpoint(model, args.checkpoint)
    model.cuda().eval()
    fmap_left, fmap_right = extract_features(model, left, right)
    offsets = torch.arange(
        -args.offset_radius,
        args.offset_radius + 1,
        args.offset_step,
        device="cuda",
        dtype=torch.float32,
    )
    scores, normalized_scores = candidate_scores(
        fmap_left, fmap_right, center, offsets
    )
    normalized_result = summarize(
        normalized_scores, center, ground_truth, valid, offsets
    )
    result = {
        "clip": args.clip,
        "offsets_full_resolution": offsets.cpu().tolist(),
        "residual_persistence": residual_persistence(
            fmap_left, center, ground_truth, valid
        ),
        "oracle_previous_loop_ranking": oracle_previous_loop_ranking(
            fmap_left,
            fmap_right,
            center,
            ground_truth,
            valid,
            offsets,
            scores,
        ),
        "normalized_candidate_ranking": normalized_result,
        **summarize(
            scores, center, ground_truth, valid, offsets
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
