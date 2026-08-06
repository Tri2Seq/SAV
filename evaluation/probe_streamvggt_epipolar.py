"""Training-only epipolar separability probe for backbone pilot features."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stereoanyvideo.models.core.stereoanyvideo import StereoAnyVideo


SCARED_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared_processed"
)
TRAINING_SEQUENCES = ((1, 1), (2, 1), (5, 2))
OFFSETS = (-4, -2, -1, 0, 1, 2, 4)
DISPARITY_SCALE = 128.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input_height", type=int, default=256)
    parser.add_argument("--window_size", type=int, default=5)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument(
        "--streamvggt_source",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/"
            "StreamVGGT"
        ),
    )
    parser.add_argument(
        "--streamvggt_checkpoint",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/"
            "weights/streamvggt/model.safetensors"
        ),
    )
    return parser.parse_args()


def load_model(path: Path) -> StereoAnyVideo:
    model = StereoAnyVideo(mixed_precision=False)
    state = torch.load(path, map_location="cpu", weights_only=False)
    state = state.get("model", state)
    if next(iter(state)).startswith("module."):
        state = {
            key.removeprefix("module."): value
            for key, value in state.items()
        }
    model.load_state_dict(state, strict=True)
    return model.cuda().eval()


def load_sequence(
    dataset_id: int,
    keyframe_id: int,
    max_frames: int,
    input_height: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    data_dir = (
        SCARED_ROOT
        / f"dataset_{dataset_id}"
        / f"keyframe_{keyframe_id}"
        / "data"
    )
    left_paths = sorted((data_dir / "left_rectified").glob("*.png"))[:max_frames]
    right_paths = sorted((data_dir / "right_rectified").glob("*.png"))[:max_frames]
    disparity_paths = sorted((data_dir / "disparity").glob("*.png"))[:max_frames]
    if not (
        len(left_paths)
        == len(right_paths)
        == len(disparity_paths)
        == max_frames
    ):
        raise RuntimeError(
            f"d{dataset_id}k{keyframe_id} does not contain {max_frames} frames"
        )

    images = []
    disparities = []
    for left_path, right_path, disparity_path in zip(
        left_paths, right_paths, disparity_paths
    ):
        pair = []
        for path in (left_path, right_path):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise IOError(path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pair.append(
                torch.from_numpy(np.ascontiguousarray(image))
                .permute(2, 0, 1)
                .float()
            )
        images.append(torch.stack(pair))
        raw = cv2.imread(str(disparity_path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise IOError(disparity_path)
        disparities.append(
            torch.from_numpy(raw.astype(np.float32) / DISPARITY_SCALE)
        )

    images = torch.stack(images)
    disparity = torch.stack(disparities)[:, None]
    native_height, native_width = disparity.shape[-2:]
    input_width = round(native_width * input_height / native_height)
    images = F.interpolate(
        images.flatten(0, 1),
        (input_height, input_width),
        mode="bilinear",
        align_corners=False,
    ).unflatten(0, (max_frames, 2))
    valid = disparity > 0
    numerator = F.interpolate(
        disparity * valid,
        (input_height, input_width),
        mode="bilinear",
        align_corners=False,
    )
    support = F.interpolate(
        valid.float(),
        (input_height, input_width),
        mode="bilinear",
        align_corners=False,
    )
    disparity = numerator / support.clamp_min(1e-6)
    disparity *= input_width / native_width
    valid = support > 0.999
    return images, disparity[:, 0], valid[:, 0]


@torch.inference_mode()
def extract_depth_features(
    model: StereoAnyVideo,
    images: torch.Tensor,
    window_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    images = images.cuda()[None]
    mean = images.new_tensor([0.485, 0.456, 0.406]).view(
        1, 1, 3, 1, 1
    )
    std = images.new_tensor([0.229, 0.224, 0.225]).view(
        1, 1, 3, 1, 1
    )
    normalized = (images / 255 - mean) / std
    views = []
    for view_index in range(2):
        windows = []
        for start in range(0, images.shape[1], window_size):
            window = normalized[
                :, start : start + window_size, view_index
            ]
            windows.append(model.depthnet(window)[0].float())
        views.append(torch.cat(windows))
    return views[0], views[1]


@torch.inference_mode()
def score_candidates(
    left: torch.Tensor,
    right: torch.Tensor,
    disparity: torch.Tensor,
    valid: torch.Tensor,
) -> dict[str, float]:
    frames, _, feature_height, feature_width = left.shape
    input_height, input_width = disparity.shape[-2:]
    feature_disparity = F.interpolate(
        disparity[:, None].cuda(),
        (feature_height, feature_width),
        mode="bilinear",
        align_corners=False,
    )[:, 0]
    feature_disparity *= feature_width / input_width
    feature_valid = F.interpolate(
        valid[:, None].float().cuda(),
        (feature_height, feature_width),
        mode="nearest",
    )[:, 0].bool()

    offsets = left.new_tensor(OFFSETS) * (feature_width / input_width)
    yy, xx = torch.meshgrid(
        torch.arange(feature_height, device=left.device),
        torch.arange(feature_width, device=left.device),
        indexing="ij",
    )
    candidate_x = (
        xx[None, None]
        - feature_disparity[:, None]
        - offsets[None, :, None, None]
    )
    candidate_y = yy[None, None].expand_as(candidate_x)
    grid = torch.stack(
        (
            2 * candidate_x / max(feature_width - 1, 1) - 1,
            2 * candidate_y / max(feature_height - 1, 1) - 1,
        ),
        dim=-1,
    )
    right_bank = right[:, None].expand(
        -1, len(OFFSETS), -1, -1, -1
    )
    sampled = F.grid_sample(
        F.normalize(right_bank, dim=2).flatten(0, 1),
        grid.flatten(0, 1),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).unflatten(0, (frames, len(OFFSETS)))
    scores = (
        F.normalize(left, dim=1)[:, None] * sampled
    ).sum(dim=2)

    mask = feature_valid & (candidate_x >= 0).all(dim=1)
    mask &= (candidate_x <= feature_width - 1).all(dim=1)
    zero_index = OFFSETS.index(0)
    ranks = scores.argsort(dim=1, descending=True)
    zero_rank = (
        ranks == zero_index
    ).float().argmax(dim=1)
    positive = scores[:, zero_index]
    negative = torch.cat(
        (scores[:, :zero_index], scores[:, zero_index + 1 :]),
        dim=1,
    ).max(dim=1).values
    return {
        "pixels": int(mask.sum()),
        "recall_at_1_pct": float((zero_rank[mask] == 0).float().mean() * 100),
        "recall_at_2_pct": float((zero_rank[mask] < 2).float().mean() * 100),
        "positive_hard_negative_margin": float(
            (positive - negative)[mask].mean()
        ),
    }


def main() -> None:
    args = parse_args()
    if args.max_frames != 20 or args.window_size != 5:
        raise ValueError("The frozen probe requires 20 frames and T=5")

    sequences = {}
    for dataset_id, keyframe_id in TRAINING_SEQUENCES:
        name = f"d{dataset_id}k{keyframe_id}"
        sequences[name] = load_sequence(
            dataset_id,
            keyframe_id,
            args.max_frames,
            args.input_height,
        )

    model = load_model(args.checkpoint)
    results = {"vda": {}}
    for name, (images, disparity, valid) in sequences.items():
        left, right = extract_depth_features(
            model, images, args.window_size
        )
        results["vda"][name] = score_candidates(
            left, right, disparity, valid
        )

    model.depthnet.enable_streamvggt(
        source_root=args.streamvggt_source,
        checkpoint=args.streamvggt_checkpoint,
        state_mode="ordered",
        device=torch.device("cuda"),
    )
    for state_mode in ("ordered", "no_history", "singleton"):
        model.depthnet.set_streamvggt_state_mode(state_mode)
        results[state_mode] = {}
        for name, (images, disparity, valid) in sequences.items():
            left, right = extract_depth_features(
                model, images, args.window_size
            )
            results[state_mode][name] = score_candidates(
                left, right, disparity, valid
            )

    macro = {}
    for branch, branch_results in results.items():
        macro[branch] = {
            key: float(np.mean([row[key] for row in branch_results.values()]))
            for key in (
                "recall_at_1_pct",
                "recall_at_2_pct",
                "positive_hard_negative_margin",
            )
        }
    output = {
        "protocol": {
            "sequences": [
                f"d{dataset_id}k{keyframe_id}"
                for dataset_id, keyframe_id in TRAINING_SEQUENCES
            ],
            "offsets_full_resolution_px": list(OFFSETS),
            "input_height": args.input_height,
            "window_size": args.window_size,
            "max_frames": args.max_frames,
            "data_scope": "training only",
        },
        "macro": macro,
        "sequences": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
