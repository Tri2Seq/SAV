"""Transport stereo correspondences through a video without camera metadata.

For a left anchor pixel x0 with anchor disparity d0, the corresponding right
pixel is x0 - d0.  The two endpoints are transported independently through
the left and right videos.  Their horizontal separation in the target frame
is a new disparity hypothesis.  Forward/backward flow cycles and target-frame
vertical stereo closure provide a purely image-derived confidence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from motion_aligned_temporal_filter import (
    estimate_flows,
    load_images,
    prediction_stack,
    warp,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left_dir", type=Path, required=True)
    parser.add_argument("--right_dir", type=Path, required=True)
    parser.add_argument("--current_dir", type=Path, required=True)
    parser.add_argument("--anchor_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--flow_height", type=int, default=512)
    parser.add_argument("--flow_updates", type=int, default=12)
    parser.add_argument("--flow_batch_size", type=int, default=4)
    parser.add_argument("--cycle_threshold", type=float, default=1.5)
    parser.add_argument("--vertical_threshold", type=float, default=1.0)
    parser.add_argument("--agreement_threshold", type=float, default=2.0)
    parser.add_argument("--blend", type=float, default=0.75)
    parser.add_argument("--save_diagnostics", action="store_true")
    return parser.parse_args()


def resize_flow(flow: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    height, width = shape
    old_height, old_width = flow.shape[-2:]
    if (old_height, old_width) == shape:
        return flow
    flow = F.interpolate(
        flow[None], size=shape, mode="bilinear", align_corners=False
    )[0]
    flow[0] *= width / old_width
    flow[1] *= height / old_height
    return flow


@torch.inference_mode()
def transport(
    current: torch.Tensor,
    anchor: torch.Tensor,
    left_flows: dict[tuple[int, int], torch.Tensor],
    right_flows: dict[tuple[int, int], torch.Tensor],
    args: argparse.Namespace,
) -> tuple[
    torch.Tensor,
    list[dict[str, float]],
    list[dict[str, np.ndarray]],
]:
    frames, _, height, width = current.shape
    output = [current[0]]
    diagnostics = [{"coverage": 0.0, "mean_confidence": 0.0}]
    zero = np.zeros((height, width), dtype=np.float16)
    evidence = [
        {
            "confidence": zero,
            "left_cycle": zero,
            "right_cycle": zero,
            "vertical_error": zero,
        }
    ]
    anchor = anchor[:1]

    for target in range(1, frames):
        left_backward = resize_flow(left_flows[target, 0], (height, width))[None]
        left_forward = resize_flow(left_flows[0, target], (height, width))[None]
        right_forward = resize_flow(right_flows[0, target], (height, width))[None]
        right_backward = resize_flow(right_flows[target, 0], (height, width))[None]

        anchor_disparity, anchor_valid = warp(anchor, left_backward)
        left_return, left_return_valid = warp(left_forward, left_backward)
        left_cycle = torch.linalg.vector_norm(
            left_backward + left_return, dim=1, keepdim=True
        )

        # Offset from each target-left pixel to its anchor-right endpoint.
        right_anchor_query = left_backward.clone()
        right_anchor_query[:, :1] -= anchor_disparity
        right_forward_at_anchor, right_anchor_valid = warp(
            right_forward, right_anchor_query
        )
        right_target_query = right_anchor_query + right_forward_at_anchor
        right_return, right_target_valid = warp(
            right_backward, right_target_query
        )
        right_cycle = torch.linalg.vector_norm(
            right_forward_at_anchor + right_return, dim=1, keepdim=True
        )

        transported = -right_target_query[:, :1]
        vertical_error = right_target_query[:, 1:2].abs()
        agreement = (transported - current[target : target + 1]).abs()
        valid = (
            anchor_valid
            & left_return_valid
            & right_anchor_valid
            & right_target_valid
            & (anchor_disparity > 0)
            & (transported > 0)
            & (left_cycle < args.cycle_threshold)
            & (right_cycle < args.cycle_threshold)
            & (vertical_error < args.vertical_threshold)
            & (agreement < args.agreement_threshold)
        )
        confidence = (
            torch.exp(-left_cycle / args.cycle_threshold)
            * torch.exp(-right_cycle / args.cycle_threshold)
            * torch.exp(-vertical_error / args.vertical_threshold)
            * valid
        )
        refined = current[target : target + 1] + (
            args.blend
            * confidence
            * (transported - current[target : target + 1])
        )
        output.append(refined[0])
        diagnostics.append(
            {
                "coverage": float(valid.float().mean()),
                "mean_confidence": float(confidence.mean()),
                "mean_accepted_update": float(
                    agreement[valid].mean() if valid.any() else 0.0
                ),
            }
        )
        evidence.append(
            {
                "confidence": confidence[0, 0].cpu().numpy().astype(np.float16),
                "left_cycle": left_cycle[0, 0].cpu().numpy().astype(np.float16),
                "right_cycle": right_cycle[0, 0].cpu().numpy().astype(np.float16),
                "vertical_error": vertical_error[0, 0]
                .cpu()
                .numpy()
                .astype(np.float16),
            }
        )
    return torch.stack(output), diagnostics, evidence


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.blend <= 1.0:
        raise ValueError("blend must be in [0, 1]")
    current_np = prediction_stack(args.current_dir, args.max_frames)
    anchor_np = prediction_stack(args.anchor_dir, 1)
    frames, height, width = current_np.shape
    left_images = load_images(
        args.left_dir, "*.png", frames, args.flow_height
    )
    right_images = load_images(
        args.right_dir, "*.png", frames, args.flow_height
    )
    pairs = [(target, 0) for target in range(1, frames)]
    pairs += [(0, target) for target in range(1, frames)]
    left_flows = estimate_flows(
        left_images, pairs, args.flow_updates, args.flow_batch_size
    )
    right_flows = estimate_flows(
        right_images, pairs, args.flow_updates, args.flow_batch_size
    )
    current = torch.from_numpy(current_np)[:, None].cuda()
    anchor = torch.from_numpy(anchor_np)[:, None].cuda()
    output, diagnostics, evidence = transport(
        current, anchor, left_flows, right_flows, args
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, disparity in enumerate(output[:, 0].cpu().numpy()):
        np.save(
            args.output_dir / f"disparity_{index:05d}.npy",
            disparity.astype(np.float32),
        )
        if args.save_diagnostics:
            for name, values in evidence[index].items():
                np.save(
                    args.output_dir / f"{name}_{index:05d}.npy",
                    values,
                )
    manifest = {
        "input_contract": "rectified left/right video and stereo predictions only",
        "mechanism": "independent left/right endpoint transport",
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "per_frame": diagnostics,
        "mean_coverage": sum(row["coverage"] for row in diagnostics[1:])
        / max(frames - 1, 1),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
