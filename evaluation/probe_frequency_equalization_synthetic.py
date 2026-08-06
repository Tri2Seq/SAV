"""Synthetic hard gate for one-sided frequency equalization."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from stereoanyvideo.evaluation.probe_apct_candidate_recall import load_checkpoint
from stereoanyvideo.evaluation.probe_residual_epipolar_rotation import (
    BLOCKS,
    HORIZONTAL_OFFSETS,
    clip_root,
    feature_targets,
    load_block,
    shift_right,
    zncc_descriptor,
)
from stereoanyvideo.models.core.stereoanyvideo import StereoAnyVideo


SIGMAS = (0.5, 1.0, 1.5, 2.0)
ACTIONS = (("none", 0.0),) + tuple(
    (side, sigma) for side in ("left", "right") for sigma in SIGMAS
)
CASES = (
    "asym_left_1.0",
    "asym_right_1.0",
    "asym_left_2.0",
    "asym_right_2.0",
    "symmetric_1.0",
    "symmetric_2.0",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/StereoAnyVideo_MIX.pth"),
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def gaussian_kernel(sigma: float) -> np.ndarray:
    radius = int(np.ceil(4 * sigma))
    coordinates = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * np.square(coordinates / sigma))
    kernel /= kernel.sum()
    return kernel.astype(np.float32)


def kernel_sha256(sigma: float) -> str:
    return hashlib.sha256(gaussian_kernel(sigma).tobytes()).hexdigest()


def blur_video(images: torch.Tensor, sigma: float) -> torch.Tensor:
    kernel = gaussian_kernel(sigma)
    output = []
    for frame in images:
        image = (
            frame.permute(1, 2, 0).cpu().numpy().astype(np.float32) / 255.0
        )
        filtered = cv2.sepFilter2D(
            image,
            ddepth=cv2.CV_32F,
            kernelX=kernel,
            kernelY=kernel,
            borderType=cv2.BORDER_REFLECT_101,
        )
        output.append(
            torch.from_numpy(np.ascontiguousarray(filtered))
            .permute(2, 0, 1)
            .float()
            * 255.0
        )
    return torch.stack(output)


def inject_case(
    left: torch.Tensor,
    right: torch.Tensor,
    name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    parts = name.split("_")
    sigma = float(parts[-1])
    if parts[0] == "symmetric":
        return blur_video(left, sigma), blur_video(right, sigma)
    if parts[1] == "left":
        return blur_video(left, sigma), right
    return left, blur_video(right, sigma)


@torch.inference_mode()
def sav_descriptor(
    model: StereoAnyVideo,
    images: torch.Tensor,
) -> torch.Tensor:
    video = images.cuda()[None] / 255.0
    mean = video.new_tensor([0.485, 0.456, 0.406]).view(
        1, 1, 3, 1, 1
    )
    std = video.new_tensor([0.229, 0.224, 0.225]).view(
        1, 1, 3, 1, 1
    )
    video = (video - mean) / std
    depth = model.depthnet(video)
    frame = model.fnet(video.flatten(0, 1)).unflatten(
        0, (1, video.shape[1])
    )
    return F.normalize(torch.cat((depth, frame), dim=2)[0].float(), dim=1)


@torch.inference_mode()
def view_descriptors(
    model: StereoAnyVideo,
    images: torch.Tensor,
    feature_size: tuple[int, int] | None = None,
) -> dict[str, torch.Tensor]:
    sav = sav_descriptor(model, images)
    if feature_size is not None and sav.shape[-2:] != feature_size:
        raise RuntimeError("Descriptor feature sizes differ across actions")
    return {
        "sav": sav,
        "zncc": zncc_descriptor(images, sav.shape[-2:]),
    }


def action_name(action: tuple[str, float]) -> str:
    side, sigma = action
    return "none" if side == "none" else f"{side}-{sigma:.1f}"


def action_priority(action: tuple[str, float]) -> tuple[int, float, int]:
    side, sigma = action
    if side == "none":
        return (0, 0.0, 0)
    return (1, sigma, 0 if side == "left" else 1)


def select_action(scores: dict[str, float]) -> tuple[str, float]:
    best = max(scores.values())
    tied = [
        action
        for action in ACTIONS
        if scores[action_name(action)] >= best - 0.05
    ]
    return min(tied, key=action_priority)


def fixed_mask(
    disparity: torch.Tensor,
    valid: torch.Tensor,
    feature_size: tuple[int, int],
) -> np.ndarray:
    height, width = feature_size
    target, feature_valid = feature_targets(disparity, valid, feature_size)
    scale = width / disparity.shape[-1]
    yy, xx = torch.meshgrid(
        torch.arange(height, device=target.device),
        torch.arange(width, device=target.device),
        indexing="ij",
    )
    candidates = (
        xx[None, None].float()
        - target[:, None]
        - target.new_tensor(HORIZONTAL_OFFSETS)[None, :, None, None] * scale
    )
    mask = (
        feature_valid
        & (xx[None] >= 4)
        & (xx[None] < width - 4)
        & (yy[None] >= 4)
        & (yy[None] < height - 4)
        & (candidates >= 0).all(dim=1)
        & (candidates <= width - 1).all(dim=1)
    )
    return mask.cpu().numpy()


@torch.inference_mode()
def horizontal_metrics(
    left: torch.Tensor,
    right: torch.Tensor,
    disparity: torch.Tensor,
    valid: torch.Tensor,
    mask: np.ndarray,
) -> dict[str, float]:
    frames, _, height, width = left.shape
    target, feature_valid = feature_targets(
        disparity, valid, (height, width)
    )
    scale = width / disparity.shape[-1]
    yy, xx = torch.meshgrid(
        torch.arange(height, device=left.device),
        torch.arange(width, device=left.device),
        indexing="ij",
    )
    offsets = left.new_tensor(HORIZONTAL_OFFSETS) * scale
    x = (
        xx[None, None].float()
        - target[:, None]
        - offsets[None, :, None, None]
    )
    y = yy[None, None].float().expand_as(x)
    grid = torch.stack(
        (
            2 * x / max(width - 1, 1) - 1,
            2 * y / max(height - 1, 1) - 1,
        ),
        dim=-1,
    )
    sampled = F.grid_sample(
        right[:, None]
        .expand(-1, len(HORIZONTAL_OFFSETS), -1, -1, -1)
        .flatten(0, 1),
        grid.flatten(0, 1),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).unflatten(0, (frames, len(HORIZONTAL_OFFSETS)))
    scores = (left[:, None] * sampled).sum(dim=2)
    active = feature_valid & torch.from_numpy(mask).to(left.device)
    zero = int(np.where(HORIZONTAL_OFFSETS == 0)[0][0])
    positive = scores[:, zero]
    negative = torch.cat((scores[:, :zero], scores[:, zero + 1 :]), dim=1)
    return {
        "pixels": int(active.sum()),
        "top1_pct": float(
            (scores.argmax(dim=1)[active] == zero).float().mean() * 100
        ),
        "pairwise_pct": float(
            (positive[:, None] > negative)
            .float()
            .permute(0, 2, 3, 1)[active]
            .mean()
            * 100
        ),
    }


def pair_for_action(
    cache: dict[str, dict[float, dict[str, torch.Tensor]]],
    action: tuple[str, float],
    descriptor: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    side, sigma = action
    left_sigma = sigma if side == "left" else 0.0
    right_sigma = sigma if side == "right" else 0.0
    return (
        cache["left"][left_sigma][descriptor],
        cache["right"][right_sigma][descriptor],
    )


def shared_pair(
    cache: dict[str, dict[float, dict[str, torch.Tensor]]],
    sigma: float,
    descriptor: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        cache["left"][sigma][descriptor],
        cache["right"][sigma][descriptor],
    )


def build_block(
    model: StereoAnyVideo,
    start: int,
    end: int,
    case: str,
) -> dict:
    images, _, _, _ = load_block(clip_root("d1_k1"), start, end, 256)
    left = images[:, 0]
    right = shift_right(left, 16)
    left, right = inject_case(left, right, case)
    disparity = torch.full((10, 256, 320), 16.0)
    valid = torch.zeros_like(disparity, dtype=torch.bool)
    valid[:, 16:-16, 24:-8] = True
    cache: dict[str, dict[float, dict[str, torch.Tensor]]] = {
        "left": {},
        "right": {},
    }
    feature_size = None
    for side, base in (("left", left), ("right", right)):
        for sigma in (0.0,) + SIGMAS:
            variant = base if sigma == 0 else blur_video(base, sigma)
            cache[side][sigma] = view_descriptors(
                model, variant, feature_size
            )
            feature_size = cache[side][sigma]["sav"].shape[-2:]
    mask = fixed_mask(disparity, valid, feature_size)
    metrics = {"sav": {}, "zncc": {}}
    for descriptor in metrics:
        for action in ACTIONS:
            pair = pair_for_action(cache, action, descriptor)
            metrics[descriptor][action_name(action)] = horizontal_metrics(
                *pair, disparity, valid, mask
            )
    return {
        "cache": cache,
        "disparity": disparity,
        "valid": valid,
        "mask": mask,
        "metrics": metrics,
    }


def evaluate_control(
    block: dict,
    action: tuple[str, float],
    descriptor: str,
    control: str,
) -> dict[str, float]:
    side, sigma = action
    if side == "none":
        pair = pair_for_action(block["cache"], ("none", 0.0), descriptor)
    elif control == "selected":
        pair = pair_for_action(block["cache"], action, descriptor)
    elif control == "wrong_side":
        pair = pair_for_action(
            block["cache"],
            ("right" if side == "left" else "left", sigma),
            descriptor,
        )
    elif control == "shared":
        pair = shared_pair(block["cache"], sigma, descriptor)
    elif control == "none":
        pair = pair_for_action(block["cache"], ("none", 0.0), descriptor)
    else:
        raise ValueError(control)
    return horizontal_metrics(
        *pair,
        block["disparity"],
        block["valid"],
        block["mask"],
    )


def main() -> None:
    args = parse_args()
    torch.manual_seed(0)
    model = StereoAnyVideo(mixed_precision=False)
    load_checkpoint(model, args.checkpoint)
    model = model.cuda().eval()
    blocks = [
        build_block(model, start, end, args.case) for start, end in BLOCKS
    ]

    folds = []
    for target_index, target in enumerate(blocks):
        source_indices = [
            index for index in range(len(BLOCKS)) if index != target_index
        ]
        fold = {"target_block": list(BLOCKS[target_index]), "directions": {}}
        for selector, scorer in (("sav", "zncc"), ("zncc", "sav")):
            source_scores = {}
            for action in ACTIONS:
                name = action_name(action)
                source_scores[name] = float(
                    np.mean(
                        [
                            blocks[index]["metrics"][selector][name][
                                "pairwise_pct"
                            ]
                            for index in source_indices
                        ]
                    )
                )
            selected = select_action(source_scores)
            controls = {
                name: evaluate_control(target, selected, scorer, name)
                for name in ("none", "selected", "wrong_side", "shared")
            }
            fold["directions"][f"{selector}_to_{scorer}"] = {
                "selected_action": action_name(selected),
                "source_macro_pairwise_pct": source_scores,
                "target_controls": controls,
                "top1_gain_points": (
                    controls["selected"]["top1_pct"]
                    - controls["none"]["top1_pct"]
                ),
                "pairwise_gain_points": (
                    controls["selected"]["pairwise_pct"]
                    - controls["none"]["pairwise_pct"]
                ),
            }
        folds.append(fold)

    output = {
        "case": args.case,
        "data_scope": "known-correspondence synthetic pairs from d1_k1",
        "blocks": [list(block) for block in BLOCKS],
        "kernel_sha256": {
            str(sigma): kernel_sha256(sigma) for sigma in SIGMAS
        },
        "folds": folds,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"case": args.case, "output": str(args.output)}))


if __name__ == "__main__":
    main()
