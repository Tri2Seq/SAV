"""Test frozen SAV descriptors on the exact same-time coarse candidates."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from predict_sav_scared import load_video


SCARED_DISPARITY_SCALE = 128.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip_root", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prediction_root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument(
        "--temperatures",
        type=float,
        nargs="+",
        default=(0.01, 0.03, 0.1, 0.3, 1.0),
    )
    return parser.parse_args()


def fnet_features(encoder, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    features = encoder.relu1(encoder.norm1(encoder.conv1(images)))
    half = encoder.layer1(features)
    features = encoder.layer2(half)
    features = encoder.layer3(features)
    return half, encoder.conv2(features)


def sample_features(
    feature: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    height, width = feature.shape[-2:]
    grid_x = 2.0 * x / (width - 1) - 1.0
    grid_y = 2.0 * y / (height - 1) - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1)
    return F.grid_sample(feature, grid, align_corners=True)


def candidate_scores(
    left: torch.Tensor,
    right: torch.Tensor,
    candidates: torch.Tensor,
    native_width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    frames, _, height, width = left.shape
    y, x = torch.meshgrid(
        torch.arange(height, device=left.device),
        torch.arange(width, device=left.device),
        indexing="ij",
    )
    x = x[None].expand(frames, -1, -1).float()
    y = y[None].expand(frames, -1, -1).float()
    left = F.normalize(left, dim=1)
    right = F.normalize(right, dim=1)
    native_per_cell = native_width / width
    scores = []
    valid = []
    for index in range(candidates.shape[1]):
        right_x = x - candidates[:, index] / native_per_cell
        sampled = sample_features(right, right_x, y)
        scores.append((left * sampled).sum(dim=1))
        valid.append((right_x >= 0) & (right_x <= width - 1))
    return torch.stack(scores, dim=1), torch.stack(valid, dim=1)


def quarter_candidate_scores(
    left: torch.Tensor,
    right: torch.Tensor,
    candidates: torch.Tensor,
    native_width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    target_height, target_width = candidates.shape[-2:]
    source_height, source_width = left.shape[-2:]
    y, x = torch.meshgrid(
        torch.arange(target_height, device=left.device),
        torch.arange(target_width, device=left.device),
        indexing="ij",
    )
    x = x.float() * (source_width - 1) / (target_width - 1)
    y = y.float() * (source_height - 1) / (target_height - 1)
    x = x[None].expand(left.shape[0], -1, -1)
    y = y[None].expand(left.shape[0], -1, -1)
    left = F.normalize(sample_features(left, x, y), dim=1)
    right = F.normalize(right, dim=1)
    native_per_cell = native_width / source_width
    scores = []
    valid = []
    for index in range(candidates.shape[1]):
        right_x = x - candidates[:, index] / native_per_cell
        sampled = sample_features(right, right_x, y)
        scores.append((left * sampled).sum(dim=1))
        valid.append((right_x >= 0) & (right_x <= source_width - 1))
    return torch.stack(scores, dim=1), torch.stack(valid, dim=1)


def select_candidates(
    candidates: torch.Tensor,
    scores: torch.Tensor,
    valid: torch.Tensor,
    fallback: torch.Tensor,
    temperature: float | None,
) -> torch.Tensor:
    scores = scores.masked_fill(~valid, -1e4)
    any_valid = valid.any(dim=1)
    if temperature is None:
        index = scores.argmax(dim=1, keepdim=True)
        selected = candidates.gather(1, index).squeeze(1)
    else:
        weights = torch.softmax(scores / temperature, dim=1)
        selected = (weights * candidates).sum(dim=1)
    return torch.where(any_valid, selected, fallback)


def disparity_metrics(
    prediction: np.ndarray, target: np.ndarray, mask: np.ndarray
) -> dict[str, float]:
    error = np.abs(prediction[mask] - target[mask])
    return {
        "epe_px": float(error.mean()),
        "bad1_pct": float((error > 1.0).mean() * 100.0),
        "bad2_pct": float((error > 2.0).mean() * 100.0),
    }


def evaluate_predictions(
    predictions: torch.Tensor,
    gt_paths: list[Path],
) -> dict[str, float]:
    predictions = predictions[:, None]
    native_height, native_width = cv2.imread(
        str(gt_paths[0]), cv2.IMREAD_UNCHANGED
    ).shape
    predictions = F.interpolate(
        predictions,
        size=(native_height, native_width),
        mode="bilinear",
        align_corners=False,
    )[:, 0].cpu().numpy()
    rows = []
    for prediction, gt_path in zip(predictions, gt_paths):
        target = (
            cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
            / SCARED_DISPARITY_SCALE
        )
        mask = (target > 0) & np.isfinite(prediction) & (prediction > 0)
        rows.append(disparity_metrics(prediction, target, mask))
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in ("epe_px", "bad1_pct", "bad2_pct")
    }


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from stereoanyvideo.models.stereoanyvideo_model import StereoAnyVideoModel

    model = StereoAnyVideoModel(model_weights=str(args.checkpoint)).eval().model
    results = {}
    for clip_dir in sorted(args.clip_root.iterdir()):
        if not clip_dir.is_dir():
            continue
        dataset, keyframe = clip_dir.name.split("_")
        keyframe_dir = (
            args.data_root
            / f"dataset_{dataset.removeprefix('d')}"
            / f"keyframe_{keyframe.removeprefix('k')}"
        )
        video = load_video(keyframe_dir, args.max_frames, "none", 32.0)
        frames, _, _, native_height, native_width = video.shape
        input_width = round(native_width * args.input_height / native_height)
        video = F.interpolate(
            video.flatten(0, 1),
            size=(args.input_height, input_width),
            mode="bilinear",
            align_corners=False,
        ).unflatten(0, (frames, 2)).cuda()
        mean = video.new_tensor((0.485, 0.456, 0.406))[None, None, :, None, None]
        std = video.new_tensor((0.229, 0.224, 0.225))[None, None, :, None, None]
        video = (video / 255.0 - mean) / std

        with torch.inference_mode():
            half_left, quarter_left_conv = fnet_features(model.fnet, video[:, 0])
            half_right, quarter_right_conv = fnet_features(model.fnet, video[:, 1])
            depth_left = model.depthnet(video[None, :, 0])[0]
            depth_right = model.depthnet(video[None, :, 1])[0]
            quarter_left = torch.cat((depth_left, quarter_left_conv), dim=1)
            quarter_right = torch.cat((depth_right, quarter_right_conv), dim=1)

            prediction_dir = args.prediction_root / clip_dir.name
            coarse = torch.from_numpy(
                np.stack(
                    [
                        np.load(path)
                        for path in sorted(
                            prediction_dir.glob("coarse_disparity_*.npy")
                        )[:frames]
                    ]
                )
            ).cuda()
            candidates = F.unfold(
                coarse[:, None], kernel_size=3, padding=1
            ).view(frames, 9, *coarse.shape[-2:])
            candidate_exists = F.unfold(
                torch.ones_like(coarse[:, None]), kernel_size=3, padding=1
            ).view(frames, 9, *coarse.shape[-2:])
            candidates *= native_width / coarse.shape[-1]
            candidates = F.interpolate(
                candidates,
                size=half_left.shape[-2:],
                mode="nearest",
            )
            candidate_exists = F.interpolate(
                candidate_exists,
                size=half_left.shape[-2:],
                mode="nearest",
            ).bool()
            fallback = F.interpolate(
                torch.from_numpy(
                    np.stack(
                        [
                            np.load(path)
                            for path in sorted(
                                prediction_dir.glob("disparity_*.npy")
                            )[:frames]
                        ]
                    )
                ).cuda()[:, None],
                size=half_left.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )[:, 0]

            half_scores, half_valid = candidate_scores(
                half_left, half_right, candidates, native_width
            )
            quarter_scores, quarter_valid = quarter_candidate_scores(
                quarter_left, quarter_right, candidates, native_width
            )
            half_valid &= candidate_exists
            quarter_valid &= candidate_exists
            valid = half_valid & quarter_valid
            centered_half = half_scores - half_scores[:, 4:5]
            centered_quarter = quarter_scores - quarter_scores[:, 4:5]

            predictions = {
                "half_top1": select_candidates(
                    candidates, half_scores, half_valid, fallback, None
                ),
                "quarter_top1": select_candidates(
                    candidates, quarter_scores, quarter_valid, fallback, None
                ),
                "innovation_top1": select_candidates(
                    candidates,
                    centered_half - centered_quarter,
                    valid,
                    fallback,
                    None,
                ),
            }
            for temperature in args.temperatures:
                suffix = f"{temperature:g}"
                predictions[f"half_soft_t{suffix}"] = select_candidates(
                    candidates,
                    half_scores,
                    half_valid,
                    fallback,
                    temperature,
                )
                predictions[f"quarter_soft_t{suffix}"] = select_candidates(
                    candidates,
                    quarter_scores,
                    quarter_valid,
                    fallback,
                    temperature,
                )
                predictions[f"innovation_soft_t{suffix}"] = select_candidates(
                    candidates,
                    centered_half - centered_quarter,
                    valid,
                    fallback,
                    temperature,
                )

        gt_paths = sorted((keyframe_dir / "data" / "disparity").glob("*.png"))[
            :frames
        ]
        results[clip_dir.name] = {
            name: evaluate_predictions(prediction, gt_paths)
            for name, prediction in predictions.items()
        }
        print(f"Evaluated {clip_dir.name}", flush=True)

    methods = next(iter(results.values())).keys()
    summary = {
        method: {
            metric: float(
                np.mean([clip_results[method][metric] for clip_results in results.values()])
            )
            for metric in ("epe_px", "bad1_pct", "bad2_pct")
        }
        for method in methods
    }
    output = {"summary": summary, "per_clip": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
