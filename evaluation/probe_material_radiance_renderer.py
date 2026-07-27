"""Audit the material-point counterfactual radiance renderer before training."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models.optical_flow import (
    Raft_Small_Weights,
    raft_small,
)

from stereoanyvideo.datasets.endo_datasets import SCAREDDataset
from stereoanyvideo.models.core.material_radiance import (
    material_radiance_counterfactual,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split_file",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/EndoDAV/"
            "splits/scared_video/train_files.txt"
        ),
    )
    parser.add_argument("--max_clips", type=int, default=24)
    parser.add_argument("--flow_height", type=int, default=256)
    parser.add_argument("--flow_updates", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def read_split(path: Path) -> set[tuple[int, int]]:
    keys = set()
    for line in path.read_text().splitlines():
        match = re.search(r"dataset(\d+)/keyframe(\d+)", line)
        if match:
            keys.add((int(match.group(1)), int(match.group(2))))
    if not keys:
        raise ValueError(f"No SCARED sequence keys found in {path}")
    return keys


@torch.inference_mode()
def estimate_flow(
    model: torch.nn.Module,
    first: torch.Tensor,
    second: torch.Tensor,
    height: int,
    updates: int,
) -> torch.Tensor:
    native_height, native_width = first.shape[-2:]
    width = round(native_width * height / native_height / 8) * 8
    first_small = F.interpolate(
        first, (height, width), mode="bilinear", align_corners=False
    )
    second_small = F.interpolate(
        second, (height, width), mode="bilinear", align_corners=False
    )
    first_small, second_small = Raft_Small_Weights.DEFAULT.transforms()(
        first_small, second_small
    )
    flow = model(
        first_small, second_small, num_flow_updates=updates
    )[-1]
    flow = F.interpolate(
        flow,
        (native_height, native_width),
        mode="bilinear",
        align_corners=False,
    )
    flow[:, 0] *= native_width / width
    flow[:, 1] *= native_height / height
    return flow


def quantiles(values: list[torch.Tensor]) -> dict[str, float]:
    sampled = []
    for value in values:
        value = value.detach().float().cpu()
        if value.numel() > 200_000:
            indices = torch.linspace(
                0,
                value.numel() - 1,
                200_000,
                dtype=torch.long,
            )
            value = value[indices]
        sampled.append(value)
    merged = torch.cat(sampled)
    points = torch.tensor([0.01, 0.5, 0.9, 0.99])
    result = torch.quantile(merged, points).tolist()
    return dict(zip(("p01", "median", "p90", "p99"), result))


def main() -> None:
    args = parse_args()
    dataset = SCAREDDataset(
        split="train",
        dataset_ids=list(range(1, 8)),
        sample_len=5,
        only_first_n_samples=1,
        sequence_keys=read_split(args.split_file),
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    motion_model = raft_small(
        weights=Raft_Small_Weights.DEFAULT,
        progress=False,
    ).cuda().eval()

    valid_pixels = 0
    support_pixels = 0
    right_support_pixels = 0
    newly_clipped_pixels = 0
    natural_values = []
    correct_values = []
    shuffled_values = []
    cycle_values = []
    precycle_pixels = 0
    correct_histogram = torch.zeros(512, dtype=torch.float64)
    shuffled_histogram = torch.zeros(512, dtype=torch.float64)
    for clip_index, batch in enumerate(loader):
        if clip_index >= args.max_clips:
            break
        images = batch["img"].cuda() / 255.0
        disparity = batch["disp"][:, :, 0, 0].cuda()
        valid = batch["valid_disp"][:, :, 0].cuda().bool()
        target_index = 2
        source_index = 1 if clip_index % 2 == 0 else 3
        left = images[:, :, 0]
        right = images[:, :, 1]
        target_to_source = estimate_flow(
            motion_model,
            left[:, target_index],
            left[:, source_index],
            args.flow_height,
            args.flow_updates,
        )
        source_to_target = estimate_flow(
            motion_model,
            left[:, source_index],
            left[:, target_index],
            args.flow_height,
            args.flow_updates,
        )
        common = (
            left[:, target_index],
            right[:, target_index],
            left[:, source_index],
            right[:, source_index],
            disparity[:, target_index],
            disparity[:, source_index],
            valid[:, target_index],
            valid[:, source_index],
            target_to_source,
            source_to_target,
        )
        _, correct = material_radiance_counterfactual(*common)
        _, shuffled = material_radiance_counterfactual(*common, shuffled=True)
        support = correct["left_support"]
        right_support = correct["right_support"]
        valid_pixels += int(valid[:, target_index].sum())
        support_pixels += int(support.sum())
        precycle_pixels += int(correct["precycle_support"].sum())
        right_support_pixels += int(right_support.sum())
        unclipped = correct["unclipped_right"]
        newly_clipped_pixels += int(
            (
                (unclipped > 1).any(dim=1)
                & right_support
            ).sum()
        )
        natural_values.append(
            correct["target_residual"]
            .abs()
            .permute(0, 2, 3, 1)[
                valid[:, target_index] & correct["target_match_valid"]
            ]
            .flatten()
        )
        correct_values.append(
            correct["transported_residual"]
            .abs()
            .permute(0, 2, 3, 1)[support]
            .flatten()
        )
        cycle_values.append(
            correct["cycle_error"][correct["precycle_support"]]
        )
        shuffled_values.append(
            shuffled["transported_residual"]
            .abs()
            .permute(0, 2, 3, 1)[support]
            .flatten()
        )
        correct_histogram += torch.histc(
            correct_values[-1].detach().float().cpu().clamp_max(4),
            bins=512,
            min=0,
            max=4,
        ).double()
        shuffled_histogram += torch.histc(
            shuffled_values[-1].detach().float().cpu().clamp_max(4),
            bins=512,
            min=0,
            max=4,
        ).double()

    natural = quantiles(natural_values)
    correct = quantiles(correct_values)
    shuffled = quantiles(shuffled_values)
    cycle = quantiles(cycle_values)
    histogram_quantile_gap = max(
        abs(correct[name] - shuffled[name])
        for name in ("median", "p90", "p99")
    )
    histogram_total_variation = float(
        0.5
        * (
            correct_histogram / correct_histogram.sum()
            - shuffled_histogram / shuffled_histogram.sum()
        )
        .abs()
        .sum()
    )
    support_fraction = support_pixels / valid_pixels
    precycle_support_fraction = precycle_pixels / valid_pixels
    new_saturation_fraction = newly_clipped_pixels / right_support_pixels
    gates = {
        "support_at_least_70_percent": support_fraction >= 0.70,
        "new_saturation_below_5_percent": new_saturation_fraction < 0.05,
        "correct_shuffled_histograms_match": histogram_total_variation < 1e-8,
        "counterfactual_median_within_natural_range": (
            natural["p01"] <= correct["median"] <= natural["p99"]
        ),
        "counterfactual_p90_within_natural_range": (
            natural["p01"] <= correct["p90"] <= natural["p99"]
        ),
    }
    output = {
        "protocol": {
            "clips": min(len(dataset), args.max_clips),
            "frames_per_clip": 5,
            "target_frame": 2,
            "source_frame": "alternating 1 and 3",
            "flow_height": args.flow_height,
            "flow_updates": args.flow_updates,
            "cycle_threshold_px": 1.0,
        },
        "support_fraction": support_fraction,
        "precycle_support_fraction": precycle_support_fraction,
        "new_saturation_fraction": new_saturation_fraction,
        "cycle_error_px": cycle,
        "natural_abs_log_residual": natural,
        "correct_abs_log_residual": correct,
        "shuffled_abs_log_residual": shuffled,
        "correct_shuffled_max_quantile_gap": histogram_quantile_gap,
        "correct_shuffled_histogram_total_variation": (
            histogram_total_variation
        ),
        "gates": gates,
        "renderer_pass": all(gates.values()),
    }
    rendered = json.dumps(output, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
