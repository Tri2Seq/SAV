#!/usr/bin/env python3
"""Evaluate the S3L reproduction with clip-macro and pooled metrics separated."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from datasets.scared_s3l import S3LScaredVideoDataset
from models.s3l import S3LDepthModel


@dataclass
class DepthMetricAccumulator:
    count: int = 0
    frames: int = 0
    abs_rel_sum: float = 0.0
    depth_abs_error_sum: float = 0.0
    sq_rel_sum: float = 0.0
    squared_error_sum: float = 0.0
    squared_log_error_sum: float = 0.0
    delta1_count: int = 0
    delta2_count: int = 0
    delta3_count: int = 0
    disparity_count: int = 0
    disparity_abs_error_sum: float = 0.0
    disparity_bad2_count: int = 0

    def update(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        valid: torch.Tensor,
        disparity_prediction: torch.Tensor | None = None,
        disparity_target: torch.Tensor | None = None,
    ) -> None:
        prediction, target = prediction[valid].double(), target[valid].double()
        if not target.numel():
            return
        prediction = prediction.clamp_min(1e-6)
        target = target.clamp_min(1e-6)
        difference = prediction - target
        ratio = torch.maximum(target / prediction, prediction / target)
        self.count += target.numel()
        self.frames += 1
        self.abs_rel_sum += float((difference.abs() / target).sum())
        self.depth_abs_error_sum += float(difference.abs().sum())
        self.sq_rel_sum += float((difference.square() / target).sum())
        self.squared_error_sum += float(difference.square().sum())
        self.squared_log_error_sum += float((prediction.log() - target.log()).square().sum())
        self.delta1_count += int((ratio < 1.25).sum())
        self.delta2_count += int((ratio < 1.25**2).sum())
        self.delta3_count += int((ratio < 1.25**3).sum())
        if disparity_prediction is not None and disparity_target is not None:
            disparity_valid = valid & torch.isfinite(disparity_target) & (disparity_target > 0)
            disparity_error = (disparity_prediction[disparity_valid].double() - disparity_target[disparity_valid].double()).abs()
            self.disparity_count += disparity_error.numel()
            self.disparity_abs_error_sum += float(disparity_error.sum())
            self.disparity_bad2_count += int((disparity_error > 2.0).sum())

    def merge(self, other: "DepthMetricAccumulator") -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))

    def finalize(self) -> dict[str, float | int]:
        if not self.count:
            raise ValueError("No valid ground-truth pixels were evaluated")
        return {
            "abs_rel": self.abs_rel_sum / self.count,
            "sq_rel": self.sq_rel_sum / self.count,
            "rmse": (self.squared_error_sum / self.count) ** 0.5,
            "rmse_log": (self.squared_log_error_sum / self.count) ** 0.5,
            "delta1": self.delta1_count / self.count,
            "delta2": self.delta2_count / self.count,
            "delta3": self.delta3_count / self.count,
            "depth_mae_mm": self.depth_abs_error_sum / self.count,
            "epe_px": self.disparity_abs_error_sum / max(self.disparity_count, 1),
            "bad2": self.disparity_bad2_count / max(self.disparity_count, 1),
            "valid_pixels": self.count,
            "frames": self.frames,
        }


def checkpoint_stage(epoch: int) -> tuple[int, str]:
    if epoch < 20:
        return 1, "stereo_only"
    if epoch < 30:
        return 2, "stereo_temporal"
    return 3, "monocular_temporal_distilled"



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/s3l_scared.yaml"))
    parser.add_argument("--manifest", type=Path, default=Path("splits/s3l_scared_local.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--prediction-dir", type=Path)
    parser.add_argument(
        "--clips", nargs="*", default=None,
        help="Optional clip IDs (for example d8k0 d8k1) for parallel evaluation",
    )
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    dataset = S3LScaredVideoDataset(
        args.manifest, "test", sequence_length=1,
        image_size=tuple(config["data"]["image_size"]), include_ground_truth=True,
    )
    selected_clip_indices = set(range(len(dataset.clips)))
    if args.clips:
        requested = set(args.clips)
        available = {
            f"d{clip.dataset}k{clip.keyframe}": index
            for index, clip in enumerate(dataset.clips)
        }
        unknown = requested - available.keys()
        if unknown:
            raise ValueError(f"Unknown test clips: {sorted(unknown)}")
        selected_clip_indices = {available[clip] for clip in requested}
        dataset.samples = [
            sample for sample in dataset.samples if sample[0] in selected_clip_indices
        ]
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.workers)
    model = S3LDepthModel(
        feature_channels=tuple(config["model"]["feature_channels"]),
        hidden_channels=config["model"]["temporal_hidden_channels"],
        cost_groups=config["model"]["cost_groups"],
        disparity_min=config["model"]["disparity_min"],
        disparity_max=config["model"]["disparity_max"],
        disparity_levels=config["model"]["disparity_levels"],
    ).cuda().eval()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    checkpoint_epoch = int(state.get("epoch", 50))
    model_stage, output_branch = checkpoint_stage(checkpoint_epoch)
    model.set_training_stage(model_stage)
    per_clip: dict[str, DepthMetricAccumulator] = defaultdict(DepthMetricAccumulator)
    seen_frames: dict[str, set[int]] = defaultdict(set)
    recurrent_state = None
    active_clip = None
    with torch.inference_mode():
        for batch in loader:
            left, right = batch["left"].cuda(), batch["right"].cuda()
            clip = batch["clip_id"][0]
            if clip != active_clip:
                recurrent_state = None
                active_clip = clip
            output, recurrent_state = model.forward_step(
                left[:, 0], right[:, 0], batch["intrinsics"].cuda(),
                batch["focal_baseline"].cuda(), recurrent_state,
            )
            frame_ids = batch["frame_ids"][0].tolist()
            for time_index, frame_id in enumerate(frame_ids):
                if frame_id in seen_frames[clip]:
                    continue
                prediction = output.stereo_depth[:, time_index].cpu()
                disparity_prediction = output.stereo_disparity[:, time_index].cpu()
                target = batch["depth_gt"][:, time_index]
                disparity_target = batch["disparity_gt"][:, time_index]
                valid = torch.isfinite(target) & (target > 0)
                per_clip[clip].update(
                    prediction, target, valid, disparity_prediction, disparity_target
                )
                seen_frames[clip].add(frame_id)
                if args.prediction_dir is not None:
                    destination = args.prediction_dir / clip
                    destination.mkdir(parents=True, exist_ok=True)
                    np.save(destination / f"{frame_id:06d}.npy", prediction[0, 0].numpy().astype(np.float16))
    clip_means = {clip: accumulator.finalize() for clip, accumulator in per_clip.items()}
    metric_names = (
        "abs_rel", "sq_rel", "rmse", "rmse_log", "delta1", "delta2", "delta3",
        "depth_mae_mm", "epe_px", "bad2",
    )
    macro = {key: float(np.mean([row[key] for row in clip_means.values()])) for key in metric_names}
    pooled_accumulator = DepthMetricAccumulator()
    for accumulator in per_clip.values():
        pooled_accumulator.merge(accumulator)
    pooled = pooled_accumulator.finalize()
    expected_frames = sum(
        dataset.clips[index].frame_count for index in selected_clip_indices
    )
    evaluated_frames = sum(len(frames) for frames in seen_frames.values())
    if evaluated_frames != expected_frames:
        raise RuntimeError(f"Frame coverage mismatch: evaluated {evaluated_frames}, expected {expected_frames}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "protocol": {
            "frames": evaluated_frames,
            "clips": len(per_clip),
            "deduplicated_by_frame_id": True,
            "checkpoint_epoch": checkpoint_epoch,
            "model_stage": model_stage,
            "output_branch": output_branch,
            "selected_clips": sorted(per_clip),
        },
        "macro_equal_clip": macro,
        "pooled_valid_pixel": pooled,
        "per_clip": clip_means,
        "sufficient_statistics": {
            clip: asdict(accumulator) for clip, accumulator in per_clip.items()
        },
    }, indent=2) + "\n")
    print(json.dumps({"macro_equal_clip": macro, "pooled_valid_pixel": pooled}, indent=2))


if __name__ == "__main__":
    main()
