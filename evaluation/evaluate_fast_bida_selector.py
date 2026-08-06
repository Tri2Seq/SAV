"""Evaluate a GT-free photometric selector between Fast and BiDA disparities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


WINDOWS = (3, 5, 7)
TEMPERATURES = (0.02, 0.05, 0.1)
SCARED_DISPARITY_SCALE = 128.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--fast_root", type=Path, required=True)
    parser.add_argument("--baseline_root", type=Path, required=True)
    parser.add_argument("--d9k3_baseline_dir", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def load_image(path: Path) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return (
        torch.from_numpy(np.ascontiguousarray(image))
        .permute(2, 0, 1)
        .cuda()
        .float()
        / 255.0
    )


def grayscale(image: torch.Tensor) -> torch.Tensor:
    weights = image.new_tensor([0.299, 0.587, 0.114]).view(3, 1, 1)
    return (image * weights).sum(dim=0, keepdim=True)


def census_features(gray: torch.Tensor) -> tuple[torch.Tensor, dict[int, list[int]]]:
    patches = F.unfold(gray[None], kernel_size=7, padding=3).view(
        49, *gray.shape[-2:]
    )
    offsets = [(y - 3, x - 3) for y in range(7) for x in range(7)]
    center = patches[24:25]
    features = torch.where(patches > center, 1.0, -1.0)
    keep = [index for index in range(49) if index != 24]
    features = features[keep]
    indices = {
        window: [
            channel
            for channel, index in enumerate(keep)
            if max(abs(offsets[index][0]), abs(offsets[index][1]))
            <= window // 2
        ]
        for window in WINDOWS
    }
    return features.half(), indices


def projection(
    disparity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    height, width = disparity.shape
    y, x = torch.meshgrid(
        torch.arange(height, device=disparity.device),
        torch.arange(width, device=disparity.device),
        indexing="ij",
    )
    projected_x = x.float() - disparity
    inbounds = (
        (projected_x >= 0)
        & (projected_x <= width - 1)
        & torch.isfinite(disparity)
        & (disparity > 0)
    )

    projected_index = projected_x.round().long().clamp(0, width - 1)
    linear_index = y * width + projected_index
    zbuffer = disparity.new_full((height * width,), -torch.inf)
    zbuffer.scatter_reduce_(
        0,
        linear_index[inbounds].flatten(),
        disparity[inbounds].flatten(),
        reduce="amax",
        include_self=True,
    )
    visible = inbounds & (
        disparity >= zbuffer[linear_index.flatten()].view(height, width) - 1.0
    )

    grid_x = 2.0 * projected_x / max(width - 1, 1) - 1.0
    grid_y = 2.0 * y.float() / max(height - 1, 1) - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1)[None]
    return grid, visible, projected_x


def window_mask(
    visible: torch.Tensor, projected_x: torch.Tensor, window: int
) -> torch.Tensor:
    radius = window // 2
    height, width = visible.shape
    mask = visible & (projected_x >= radius) & (projected_x <= width - 1 - radius)
    if radius:
        mask[:radius] = False
        mask[height - radius :] = False
        mask[:, :radius] = False
        mask[:, width - radius :] = False
    return mask


def zncc_cost(
    left: torch.Tensor,
    warped_right: torch.Tensor,
    valid: torch.Tensor,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = valid[None, None].float()
    area = F.avg_pool2d(mask, window, stride=1, padding=window // 2)
    denominator = area.clamp_min(1e-6)

    def average(value: torch.Tensor) -> torch.Tensor:
        return (
            F.avg_pool2d(
                value[None] * mask,
                window,
                stride=1,
                padding=window // 2,
            )
            / denominator
        )

    left_mean = average(left)
    right_mean = average(warped_right)
    covariance = average(left * warped_right) - left_mean * right_mean
    left_variance = average(left.square()) - left_mean.square()
    right_variance = average(warped_right.square()) - right_mean.square()
    correlation = covariance / (
        left_variance.clamp_min(0) * right_variance.clamp_min(0) + 1e-8
    ).sqrt()
    reliable = (
        (area[0, 0] >= 0.75)
        & (left_variance[0, 0] >= 1e-5)
        & (right_variance[0, 0] >= 1e-5)
    )
    return (1.0 - correlation[0, 0].clamp(-1, 1)) / 2.0, reliable


@torch.inference_mode()
def candidate_costs(
    left_gray: torch.Tensor,
    right_gray: torch.Tensor,
    left_census: torch.Tensor,
    right_census: torch.Tensor,
    census_indices: dict[int, list[int]],
    disparity: torch.Tensor,
) -> tuple[dict[str, dict[int, torch.Tensor]], dict[str, dict[int, torch.Tensor]]]:
    grid, visible, projected_x = projection(disparity)
    warped_right = F.grid_sample(
        right_gray[None],
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )[0]
    warped_census = F.grid_sample(
        right_census[None],
        grid.to(right_census.dtype),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )[0]

    costs = {"census": {}, "zncc": {}, "hybrid": {}}
    masks = {"census": {}, "zncc": {}, "hybrid": {}}
    for window in WINDOWS:
        valid = window_mask(visible, projected_x, window)
        channels = census_indices[window]
        census = (
            (left_census[channels] - warped_census[channels])
            .abs()
            .float()
            .mean(dim=0)
            / 2.0
        )
        zncc, zncc_valid = zncc_cost(left_gray, warped_right, valid, window)
        costs["census"][window] = census
        costs["zncc"][window] = zncc
        costs["hybrid"][window] = 0.5 * (census + zncc)
        masks["census"][window] = valid
        masks["zncc"][window] = valid & zncc_valid
        masks["hybrid"][window] = valid & zncc_valid
    return costs, masks


def select(
    fast: torch.Tensor,
    baseline: torch.Tensor,
    fast_cost: torch.Tensor,
    baseline_cost: torch.Tensor,
    fast_valid: torch.Tensor,
    baseline_valid: torch.Tensor,
    temperature: float | None,
    standardized: bool,
) -> torch.Tensor:
    both_invalid = ~fast_valid & ~baseline_valid
    if standardized:
        common = fast_valid & baseline_valid
        fast_values = fast_cost[common]
        baseline_values = baseline_cost[common]
        fast_cost = (fast_cost - fast_values.mean()) / fast_values.std().clamp_min(
            1e-6
        )
        baseline_cost = (
            baseline_cost - baseline_values.mean()
        ) / baseline_values.std().clamp_min(1e-6)
    fast_score = fast_cost.masked_fill(~fast_valid, torch.inf)
    baseline_score = baseline_cost.masked_fill(~baseline_valid, torch.inf)
    if temperature is None:
        use_fast = fast_score < baseline_score
        output = torch.where(use_fast, fast, baseline)
    else:
        logits = torch.stack((-fast_score / temperature, -baseline_score / temperature))
        weights = torch.softmax(logits, dim=0)
        output = weights[0] * fast + weights[1] * baseline
    return torch.where(both_invalid, baseline, output)


def frame_inputs(
    args: argparse.Namespace, clip: str, frame: int
) -> tuple[torch.Tensor, ...]:
    dataset_id = int(clip[1])
    keyframe_id = int(clip[-1])
    data_dir = (
        args.data_root
        / f"dataset_{dataset_id}"
        / f"keyframe_{keyframe_id}"
        / "data"
    )
    left_path = sorted((data_dir / "left_rectified").glob("*.png"))[frame]
    right_path = sorted((data_dir / "right_rectified").glob("*.png"))[frame]
    gt_path = sorted((data_dir / "disparity").glob("*.png"))[frame]
    baseline_dir = (
        args.d9k3_baseline_dir
        if clip == "d9_k3"
        else args.baseline_root / clip
    )
    fast = torch.from_numpy(
        np.load(args.fast_root / clip / f"disparity_{frame:05d}.npy")
    ).cuda()
    baseline = torch.from_numpy(
        np.load(baseline_dir / f"disparity_{frame:05d}.npy")
    ).cuda()
    gt = torch.from_numpy(
        cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
        / SCARED_DISPARITY_SCALE
    ).cuda()
    return load_image(left_path), load_image(right_path), fast, baseline, gt


def configs() -> list[tuple[str, int, float | None, bool]]:
    return [
        (metric, window, temperature, standardized)
        for metric in ("census", "zncc", "hybrid")
        for window in WINDOWS
        for temperature in (None, *TEMPERATURES)
        for standardized in (False, True)
    ]


def config_name(config: tuple[str, int, float | None, bool]) -> str:
    metric, window, temperature, standardized = config
    mode = "hard" if temperature is None else f"t{temperature:.2f}"
    suffix = "_standardized" if standardized else ""
    return f"{metric}_w{window}_{mode}{suffix}"


@torch.inference_mode()
def evaluate(args: argparse.Namespace) -> tuple[dict, tuple[str, int, float | None, bool]]:
    clips = [f"d{dataset}_k{keyframe}" for dataset in (8, 9) for keyframe in range(4)]
    grid = configs()
    errors = {config_name(config): {clip: [] for clip in clips} for config in grid}
    references = {
        name: {clip: [] for clip in clips}
        for name in ("baseline", "fast", "pixel_oracle")
    }

    for clip in clips:
        for frame in range(args.max_frames):
            left, right, fast, baseline, gt = frame_inputs(args, clip, frame)
            left_gray = grayscale(left)
            right_gray = grayscale(right)
            left_census, census_indices = census_features(left_gray)
            right_census, _ = census_features(right_gray)
            fast_costs, fast_masks = candidate_costs(
                left_gray,
                right_gray,
                left_census,
                right_census,
                census_indices,
                fast,
            )
            baseline_costs, baseline_masks = candidate_costs(
                left_gray,
                right_gray,
                left_census,
                right_census,
                census_indices,
                baseline,
            )
            valid = (
                (gt > 0)
                & torch.isfinite(fast)
                & (fast > 0)
                & torch.isfinite(baseline)
                & (baseline > 0)
            )
            fast_error = (fast[valid] - gt[valid]).abs()
            baseline_error = (baseline[valid] - gt[valid]).abs()
            references["fast"][clip].append(fast_error.mean().item())
            references["baseline"][clip].append(baseline_error.mean().item())
            references["pixel_oracle"][clip].append(
                torch.minimum(fast_error, baseline_error).mean().item()
            )
            for metric, window, temperature, standardized in grid:
                prediction = select(
                    fast,
                    baseline,
                    fast_costs[metric][window],
                    baseline_costs[metric][window],
                    fast_masks[metric][window],
                    baseline_masks[metric][window],
                    temperature,
                    standardized,
                )
                name = config_name((metric, window, temperature, standardized))
                errors[name][clip].append(
                    (prediction[valid] - gt[valid]).abs().mean().item()
                )
        print(f"Evaluated {clip}", flush=True)

    rows = {}
    for name, clip_values in {**references, **errors}.items():
        per_clip = {
            clip: float(np.mean(values)) for clip, values in clip_values.items()
        }
        rows[name] = {
            "per_clip_epe_px": per_clip,
            "macro_epe_px": float(np.mean(list(per_clip.values()))),
        }
    best_name = min(errors, key=lambda name: rows[name]["macro_epe_px"])
    best = next(config for config in grid if config_name(config) == best_name)
    summary = {
        "protocol": "SCARED d8/d9 k0-3, first 20 frames, macro over 8 clips",
        "selector_uses_gt": False,
        "development_selection": "GT selects one global config; pixel weights use images only.",
        "windows": list(WINDOWS),
        "temperatures": list(TEMPERATURES),
        "cost_standardization": [False, True],
        "best_config": best_name,
        "best": rows[best_name],
        "references": {name: rows[name] for name in references},
        "grid": {name: rows[name] for name in errors},
    }
    return summary, best


@torch.inference_mode()
def write_best(
    args: argparse.Namespace, best: tuple[str, int, float | None, bool]
) -> Path:
    name = config_name(best)
    metric, window, temperature, standardized = best
    output_root = args.output_root / name
    clips = [f"d{dataset}_k{keyframe}" for dataset in (8, 9) for keyframe in range(4)]
    for clip in clips:
        output_dir = output_root / clip
        output_dir.mkdir(parents=True, exist_ok=True)
        for frame in range(args.max_frames):
            left, right, fast, baseline, _ = frame_inputs(args, clip, frame)
            left_gray = grayscale(left)
            right_gray = grayscale(right)
            left_census, census_indices = census_features(left_gray)
            right_census, _ = census_features(right_gray)
            fast_costs, fast_masks = candidate_costs(
                left_gray,
                right_gray,
                left_census,
                right_census,
                census_indices,
                fast,
            )
            baseline_costs, baseline_masks = candidate_costs(
                left_gray,
                right_gray,
                left_census,
                right_census,
                census_indices,
                baseline,
            )
            prediction = select(
                fast,
                baseline,
                fast_costs[metric][window],
                baseline_costs[metric][window],
                fast_masks[metric][window],
                baseline_masks[metric][window],
                temperature,
                standardized,
            )
            np.save(
                output_dir / f"disparity_{frame:05d}.npy",
                prediction.cpu().numpy().astype(np.float32),
            )
        print(f"Wrote {clip}", flush=True)
    return output_root


def main() -> None:
    args = parse_args()
    summary, best = evaluate(args)
    output_dir = write_best(args, best)
    summary["best_output_dir"] = str(output_dir)
    summary["gpu_peak_memory_gib"] = torch.cuda.max_memory_allocated() / 2**30
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
