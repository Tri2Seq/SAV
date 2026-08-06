"""Compare base Depth Anything and Endo-FASt3r epipolar candidate margins."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import DepthAnythingForDepthEstimation


OFFSETS = (-32.0, -16.0, -8.0, -4.0, 0.0, 4.0, 8.0, 16.0, 32.0)
POSITIVE = (3, 4, 5)
WRONG = (0, 1, 2, 6, 7, 8)
INPUT_HEIGHT = 256
INPUT_WIDTH = 320
PATCH_SIZE = 14


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endo_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def load_models(root: Path, checkpoint: Path, device: str):
    sys.path.insert(0, str(root))
    from networks.endo_fast3r_depth import Endo_FASt3r_depth

    adapted = Endo_FASt3r_depth()
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    missing, unexpected = adapted.load_state_dict(state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected Endo-FASt3r keys: {unexpected[:8]}")
    loaded = len(adapted.state_dict()) - len(missing)
    if loaded < 0.95 * len(adapted.state_dict()):
        raise RuntimeError(
            f"Only loaded {loaded}/{len(adapted.state_dict())} checkpoint tensors"
        )
    base = DepthAnythingForDepthEstimation.from_pretrained(
        "depth-anything/Depth-Anything-V2-Small-hf"
    )
    return base.to(device).eval(), adapted.to(device).eval(), {
        "loaded_tensors": loaded,
        "missing_tensors": len(missing),
    }


def image_tensor(image: np.ndarray, device: str) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
    tensor = tensor.float().to(device)[None] / 255.0
    return F.interpolate(
        tensor, size=(INPUT_HEIGHT, INPUT_WIDTH), mode="bilinear", align_corners=False
    )


def feature_grids(model, tensor: torch.Tensor) -> dict[str, torch.Tensor]:
    output = model.backbone.forward_with_filtered_kwargs(
        tensor, output_hidden_states=None, output_attentions=None
    )
    patch_height = INPUT_HEIGHT // PATCH_SIZE
    patch_width = INPUT_WIDTH // PATCH_SIZE
    grids = {}
    for layer, tokens in enumerate(output.feature_maps):
        if tokens.ndim == 4:
            grids[f"b{layer}"] = tokens
            continue
        if tokens.shape[1] == patch_height * patch_width + 1:
            tokens = tokens[:, 1:]
        if tokens.shape[1] != patch_height * patch_width:
            raise RuntimeError(f"Unexpected token shape {tuple(tokens.shape)}")
        grids[f"b{layer}"] = (
            tokens.reshape(1, patch_height, patch_width, -1).permute(0, 3, 1, 2)
        )
    neck = model.neck(output.feature_maps, patch_height, patch_width)
    grids.update({f"n{layer}": feature for layer, feature in enumerate(neck)})
    return grids


def sample(feature: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    height, width = feature.shape[-2:]
    grid = torch.stack(
        (
            2.0 * x / max(width - 1, 1) - 1.0,
            2.0 * y / max(height - 1, 1) - 1.0,
        ),
        dim=-1,
    )[None]
    return F.grid_sample(
        feature, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )[0]


def candidate_scores(
    left: torch.Tensor,
    right: torch.Tensor,
    disparity_native: np.ndarray,
    native_width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    left = F.normalize(left.float(), dim=1)[0]
    right = F.normalize(right.float(), dim=1)
    height, width = left.shape[-2:]
    disparity = cv2.resize(
        disparity_native, (width, height), interpolation=cv2.INTER_NEAREST
    )
    disparity = torch.from_numpy(disparity).float().to(left.device)
    disparity *= width / native_width
    y, x = torch.meshgrid(
        torch.arange(height, device=left.device, dtype=torch.float32),
        torch.arange(width, device=left.device, dtype=torch.float32),
        indexing="ij",
    )
    scores, validity = [], []
    for offset in OFFSETS:
        coordinate = x - disparity - offset * width / native_width
        scores.append((left * sample(right, coordinate, y)).sum(dim=0))
        validity.append((coordinate >= 0) & (coordinate <= width - 1))
    return torch.stack(scores), torch.stack(validity), disparity


def add(stats, name: str, stratum: str, valid: torch.Tensor, scores: torch.Tensor):
    if not valid.any():
        return
    positive = scores[list(POSITIVE)].max(dim=0).values
    wrong = scores[list(WRONG)].max(dim=0).values
    top1 = torch.isin(
        scores.argmax(dim=0), torch.tensor(POSITIVE, device=scores.device)
    )
    row = stats[f"{name}/{stratum}"]
    row["pixels"] += int(valid.sum())
    row["margin_sum"] += float((positive - wrong)[valid].sum())
    row["top1"] += int(top1[valid].sum())


def finish(stats) -> dict:
    return {
        name: {
            "pixels": int(row["pixels"]),
            "mean_margin": row["margin_sum"] / row["pixels"],
            "top1_pct": 100.0 * row["top1"] / row["pixels"],
        }
        for name, row in stats.items()
    }


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if any(int(clip.lower().split("k")[0][1:]) > 7 for clip in args.clips):
        raise ValueError("datasets8--9 are locked final tests")
    base, adapted, load_info = load_models(args.endo_root, args.checkpoint, args.device)
    stats = defaultdict(lambda: defaultdict(float))
    per_clip = {}

    for clip in args.clips:
        clip_stats = defaultdict(lambda: defaultdict(float))
        dataset, keyframe = clip.lower().split("k")
        root = (
            args.data_root
            / f"dataset_{int(dataset[1:])}"
            / f"keyframe_{int(keyframe)}"
            / "data"
        )
        left_paths = sorted((root / "left_rectified").glob("*.png"))
        right_paths = sorted((root / "right_rectified").glob("*.png"))
        target_paths = sorted((root / "disparity").glob("*.png"))
        count = min(args.max_frames, len(left_paths), len(right_paths), len(target_paths))
        for index in range(count):
            left_image = cv2.cvtColor(cv2.imread(str(left_paths[index])), cv2.COLOR_BGR2RGB)
            right_image = cv2.cvtColor(cv2.imread(str(right_paths[index])), cv2.COLOR_BGR2RGB)
            target = (
                cv2.imread(str(target_paths[index]), cv2.IMREAD_UNCHANGED).astype(np.float32)
                / 128.0
            )
            left_tensor = image_tensor(left_image, args.device)
            right_tensor = image_tensor(right_image, args.device)
            feature_pairs = {
                "base": (
                    feature_grids(base, left_tensor),
                    feature_grids(base, right_tensor),
                ),
                "endo": (
                    feature_grids(adapted.model_depth, left_tensor),
                    feature_grids(adapted.model_depth, right_tensor),
                ),
            }
            gray = cv2.cvtColor(left_image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            for family, (left_features, right_features) in feature_pairs.items():
                for layer in left_features:
                    left_feature = left_features[layer]
                    right_feature = right_features[layer]
                    scores, candidate_valid, disparity = candidate_scores(
                        left_feature, right_feature, target, target.shape[1]
                    )
                    feature_shape = disparity.shape[::-1]
                    resized_gray = cv2.resize(gray, feature_shape, interpolation=cv2.INTER_AREA)
                    gx = cv2.Sobel(resized_gray, cv2.CV_32F, 1, 0, ksize=3)
                    gy = cv2.Sobel(resized_gray, cv2.CV_32F, 0, 1, ksize=3)
                    texture = torch.from_numpy(np.sqrt(gx * gx + gy * gy)).to(args.device)
                    target_valid = torch.from_numpy(
                        cv2.resize(
                            (target > 0).astype(np.uint8),
                            feature_shape,
                            interpolation=cv2.INTER_NEAREST,
                        ).astype(bool)
                    ).to(args.device)
                    valid = target_valid & candidate_valid.all(dim=0)
                    strata = {"all": valid}
                    if valid.any():
                        strata["low_texture"] = valid & (
                            texture <= torch.quantile(texture[valid], 0.25)
                        )
                        strata["large_disparity"] = valid & (
                            disparity >= torch.quantile(disparity[valid], 0.75)
                        )
                    for stratum, mask in strata.items():
                        add(stats, f"{family}_{layer}", stratum, mask, scores)
                        add(clip_stats, f"{family}_{layer}", stratum, mask, scores)
        per_clip[clip] = finish(clip_stats)
        print(clip, json.dumps(per_clip[clip]), flush=True)

    payload = {
        "protocol": "official checkpoint is a contaminated upper bound; d8-d9 locked",
        "load": load_info,
        "offsets_native_px": OFFSETS,
        "aggregate": finish(stats),
        "per_clip": per_clip,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload["aggregate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
