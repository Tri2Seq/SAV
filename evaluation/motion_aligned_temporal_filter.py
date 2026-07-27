"""Temporally filter disparities or adaptation residuals along image motion."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.optical_flow import (
    Raft_Small_Weights,
    raft_small,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", type=Path, required=True)
    parser.add_argument("--adapted_dir", type=Path, required=True)
    parser.add_argument("--image_dir", type=Path, required=True)
    parser.add_argument("--right_image_dir", type=Path)
    parser.add_argument("--image_glob", default="*.png")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--filter_target",
        choices=("residual", "adapted"),
        default="residual",
    )
    parser.add_argument(
        "--confidence",
        choices=(
            "none",
            "photometric",
            "flow",
            "combined",
            "disparity",
            "flow_disparity",
        ),
        default="none",
    )
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument(
        "--reducer",
        choices=("mean", "median", "cauchy"),
        default="mean",
    )
    parser.add_argument("--flow_height", type=int, default=512)
    parser.add_argument("--flow_updates", type=int, default=12)
    parser.add_argument("--flow_batch_size", type=int, default=4)
    parser.add_argument(
        "--flow_control",
        choices=("correct", "identity", "temporal_shuffle"),
        default="correct",
        help="Mechanism control applied after RAFT inference.",
    )
    parser.add_argument("--photometric_tau", type=float, default=0.1)
    parser.add_argument("--flow_tau", type=float, default=1.0)
    parser.add_argument("--disparity_tau", type=float, default=1.0)
    parser.add_argument("--relative_disparity", action="store_true")
    parser.add_argument("--max_frames", type=int, default=0)
    parser.add_argument("--causal", action="store_true")
    return parser.parse_args()


def numeric_key(path: Path) -> int:
    values = re.findall(r"\d+", path.stem)
    return int(values[-1]) if values else -1


def prediction_stack(path: Path, max_frames: int) -> np.ndarray:
    paths = sorted(path.glob("disparity_*.npy"), key=numeric_key)
    if max_frames:
        paths = paths[:max_frames]
    if not paths:
        raise RuntimeError(f"No disparity predictions found in {path}")
    return np.stack(
        [np.load(item).astype(np.float32).squeeze() for item in paths]
    )


def load_images(
    image_dir: Path,
    image_glob: str,
    count: int,
    flow_height: int,
) -> torch.Tensor:
    paths = sorted(image_dir.glob(image_glob), key=numeric_key)[:count]
    if len(paths) != count:
        raise RuntimeError(
            f"Need {count} images in {image_dir}, found {len(paths)}"
        )
    images = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise IOError(f"Could not read {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        images.append(
            torch.from_numpy(np.ascontiguousarray(image))
            .permute(2, 0, 1)
            .float()
            / 255.0
        )
    images = torch.stack(images)
    native_height, native_width = images.shape[-2:]
    flow_width = round(native_width * flow_height / native_height / 8) * 8
    return F.interpolate(
        images,
        size=(flow_height, flow_width),
        mode="bilinear",
        align_corners=False,
    ).cuda()


def sampling_grid(flow: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _, _, height, width = flow.shape
    yy, xx = torch.meshgrid(
        torch.arange(height, device=flow.device),
        torch.arange(width, device=flow.device),
        indexing="ij",
    )
    x = xx[None] + flow[:, 0]
    y = yy[None] + flow[:, 1]
    valid = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    grid = torch.stack(
        (
            2.0 * x / max(width - 1, 1) - 1.0,
            2.0 * y / max(height - 1, 1) - 1.0,
        ),
        dim=-1,
    )
    return grid, valid


def warp(
    source: torch.Tensor,
    target_to_source_flow: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    grid, valid = sampling_grid(target_to_source_flow)
    warped = F.grid_sample(
        source,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return warped, valid[:, None]


@torch.inference_mode()
def estimate_flows(
    images: torch.Tensor,
    pairs: list[tuple[int, int]],
    updates: int,
    batch_size: int,
) -> dict[tuple[int, int], torch.Tensor]:
    weights = Raft_Small_Weights.DEFAULT
    model = raft_small(weights=weights, progress=False).cuda().eval()
    transforms = weights.transforms()
    flows = {}
    for start in range(0, len(pairs), batch_size):
        batch_pairs = pairs[start : start + batch_size]
        first = torch.stack([images[target] for target, _ in batch_pairs])
        second = torch.stack([images[source] for _, source in batch_pairs])
        first, second = transforms(first, second)
        predictions = model(
            first, second, num_flow_updates=updates
        )
        for pair, flow in zip(batch_pairs, predictions[-1]):
            flows[pair] = flow
    return flows


def apply_flow_control(
    flows: dict[tuple[int, int], torch.Tensor],
    mode: str,
) -> dict[tuple[int, int], torch.Tensor]:
    if mode == "correct":
        return flows
    if mode == "identity":
        return {pair: torch.zeros_like(flow) for pair, flow in flows.items()}
    controlled = {}
    for delta in sorted({source - target for target, source in flows}):
        pairs = sorted(
            pair
            for pair in flows
            if pair[1] - pair[0] == delta
        )
        if len(pairs) < 2:
            controlled.update({pair: flows[pair] for pair in pairs})
            continue
        for index, pair in enumerate(pairs):
            controlled[pair] = flows[pairs[(index + 1) % len(pairs)]]
    return controlled


def confidence_map(
    target: int,
    source: int,
    images: torch.Tensor,
    flows: dict[tuple[int, int], torch.Tensor],
    mode: str,
    photometric_tau: float,
    flow_tau: float,
) -> torch.Tensor:
    flow = flows[target, source][None]
    confidence = torch.ones_like(flow[:, :1])
    if mode in ("photometric", "combined"):
        warped_image, valid = warp(images[source : source + 1], flow)
        discrepancy = (
            images[target : target + 1] - warped_image
        ).abs().mean(dim=1, keepdim=True)
        confidence *= torch.exp(-discrepancy / photometric_tau) * valid
    if mode in ("flow", "combined", "flow_disparity"):
        reverse = flows[source, target][None]
        warped_reverse, valid = warp(reverse, flow)
        cycle_error = torch.linalg.vector_norm(
            flow + warped_reverse, dim=1, keepdim=True
        )
        confidence *= torch.exp(-cycle_error / flow_tau) * valid
    return confidence


def weighted_median(
    values: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    sorted_values, indices = torch.sort(values, dim=0)
    sorted_weights = torch.gather(weights, 0, indices)
    threshold = 0.5 * sorted_weights.sum(dim=0, keepdim=True)
    median_index = (
        sorted_weights.cumsum(dim=0) >= threshold
    ).to(torch.int64).argmax(dim=0, keepdim=True)
    return torch.gather(sorted_values, 0, median_index)[0]


def reduce_hypotheses(
    values: list[torch.Tensor],
    weights: list[torch.Tensor],
    reducer: str,
) -> torch.Tensor:
    value_stack = torch.cat(values, dim=0)
    weight_stack = torch.cat(weights, dim=0)
    if reducer == "mean":
        return (
            (value_stack * weight_stack).sum(dim=0)
            / weight_stack.sum(dim=0).clamp_min(1e-6)
        )
    center = weighted_median(value_stack, weight_stack)
    if reducer == "median":
        return center
    deviation = (value_stack - center[None]).abs()
    scale = weighted_median(deviation, weight_stack).clamp_min(0.25)
    robust_weight = 1.0 / (
        1.0 + (deviation / (2.3849 * scale[None])) ** 2
    )
    weight_stack = weight_stack * robust_weight
    return (
        (value_stack * weight_stack).sum(dim=0)
        / weight_stack.sum(dim=0).clamp_min(1e-6)
    )


@torch.inference_mode()
def filter_predictions(
    base: torch.Tensor,
    adapted: torch.Tensor,
    images: torch.Tensor,
    flows: dict[tuple[int, int], torch.Tensor],
    right_flows: dict[tuple[int, int], torch.Tensor] | None,
    args: argparse.Namespace,
) -> torch.Tensor:
    values = adapted if args.filter_target == "adapted" else adapted - base
    output = []
    frames, _, height, width = values.shape
    flow_height, flow_width = images.shape[-2:]
    for target in range(frames):
        hypotheses = [values[target : target + 1]]
        weights = [torch.ones_like(hypotheses[0])]
        lower = max(0, target - args.radius)
        upper = target + 1 if args.causal else min(frames, target + args.radius + 1)
        for source in range(lower, upper):
            if source == target:
                continue
            flow = flows[target, source][None]
            flow = F.interpolate(
                flow,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
            flow[:, 0] *= width / flow_width
            flow[:, 1] *= height / flow_height
            warped, valid = warp(values[source : source + 1], flow)
            if right_flows is not None:
                right_flow = right_flows[target, source][None]
                right_flow = F.interpolate(
                    right_flow,
                    size=(height, width),
                    mode="bilinear",
                    align_corners=False,
                )
                right_flow[:, 0] *= width / flow_width
                right_flow[:, 1] *= height / flow_height
                right_query = torch.cat(
                    (
                        -values[target : target + 1],
                        torch.zeros_like(values[target : target + 1]),
                    ),
                    dim=1,
                )
                right_flow, right_valid = warp(
                    right_flow, right_query
                )
                warped = (
                    warped
                    - flow[:, :1]
                    + right_flow[:, :1]
                )
                valid &= right_valid
            confidence = confidence_map(
                target,
                source,
                images,
                flows,
                args.confidence,
                args.photometric_tau,
                args.flow_tau,
            )
            confidence = F.interpolate(
                confidence,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
            if args.confidence in ("disparity", "flow_disparity"):
                discrepancy = (
                    warped - values[target : target + 1]
                ).abs()
                if args.relative_disparity:
                    local_scale = 0.5 * (
                        warped.abs()
                        + values[target : target + 1].abs()
                    )
                    discrepancy /= local_scale.clamp_min(1.0)
                confidence *= torch.exp(
                    -discrepancy / args.disparity_tau
                )
            weight = math.exp(
                -0.5 * ((source - target) / args.sigma) ** 2
            )
            weight_map = weight * confidence * valid
            hypotheses.append(warped)
            weights.append(weight_map)
        filtered = reduce_hypotheses(
            hypotheses, weights, args.reducer
        )[None]
        if args.filter_target == "residual":
            filtered = base[target : target + 1] + filtered
        output.append(filtered[0])
    return torch.stack(output)


def main() -> None:
    args = parse_args()
    if args.radius < 1:
        raise ValueError("--radius must be positive")
    if (
        args.right_image_dir is not None
        and args.filter_target != "adapted"
    ):
        raise ValueError(
            "Stereo flow transport is defined only for adapted disparities"
        )
    if args.sigma <= 0:
        raise ValueError("--sigma must be positive")
    if (
        args.photometric_tau <= 0
        or args.flow_tau <= 0
        or args.disparity_tau <= 0
    ):
        raise ValueError("Confidence temperatures must be positive")
    base = prediction_stack(args.base_dir, args.max_frames)
    adapted = prediction_stack(args.adapted_dir, args.max_frames)
    if base.shape != adapted.shape:
        raise RuntimeError(
            f"Prediction shape mismatch: {base.shape} versus {adapted.shape}"
        )
    frames = len(base)
    images = load_images(
        args.image_dir, args.image_glob, frames, args.flow_height
    )
    right_images = None
    if args.right_image_dir is not None:
        right_images = load_images(
            args.right_image_dir,
            args.image_glob,
            frames,
            args.flow_height,
        )
    pairs = []
    for target in range(frames):
        lower = max(0, target - args.radius)
        upper = target + 1 if args.causal else min(
            frames, target + args.radius + 1
        )
        pairs.extend(
            (target, source)
            for source in range(lower, upper)
            if source != target
        )
    if args.confidence in ("flow", "combined", "flow_disparity"):
        pairs = sorted(set(pairs) | {(source, target) for target, source in pairs})
    flows = estimate_flows(
        images,
        pairs,
        args.flow_updates,
        args.flow_batch_size,
    )
    flows = apply_flow_control(flows, args.flow_control)
    right_flows = None
    if right_images is not None:
        right_flows = estimate_flows(
            right_images,
            pairs,
            args.flow_updates,
            args.flow_batch_size,
        )
        right_flows = apply_flow_control(
            right_flows, args.flow_control
        )
    base_tensor = torch.from_numpy(base)[:, None].cuda()
    adapted_tensor = torch.from_numpy(adapted)[:, None].cuda()
    output = filter_predictions(
        base_tensor,
        adapted_tensor,
        images,
        flows,
        right_flows,
        args,
    ).cpu().numpy()[:, 0]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, prediction in enumerate(output):
        np.save(
            args.output_dir / f"disparity_{index:05d}.npy",
            prediction.astype(np.float32),
        )
    print(
        f"Wrote {len(output)} {args.filter_target} predictions "
        f"(confidence={args.confidence}, flow={args.flow_control}) "
        f"to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
