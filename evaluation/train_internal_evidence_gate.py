"""Train the fixed internal-evidence mixture gate with dataset LODO."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


METRICS = ("epe_px", "bad1_pct", "bad2_pct")
PATCH_HEIGHT = 32
PATCH_WIDTH = 48
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4


class InternalEvidenceGate(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(576, 32, 1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 1, 3, padding=1),
        )

    def forward(self, evidence: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.head(evidence))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("train-fold", "aggregate"), required=True)
    parser.add_argument("--data_root", type=Path)
    parser.add_argument(
        "--cache_root",
        type=Path,
        default=Path("/tmp/internal_evidence_source"),
    )
    parser.add_argument("--held_dataset", type=int, choices=range(1, 8))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--fold_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def dataset_id(clip: str) -> int:
    return int(clip.split("_", 1)[0].removeprefix("d"))


def source_clips(cache_root: Path) -> list[str]:
    promoted_root = cache_root / "promoted"
    return sorted(
        path.name
        for path in promoted_root.iterdir()
        if path.is_dir() and dataset_id(path.name) in range(1, 8)
    )


def gt_path(data_root: Path, clip: str, index: int) -> Path:
    dataset, keyframe = clip.split("_")
    paths = sorted(
        (
            data_root
            / f"dataset_{dataset.removeprefix('d')}"
            / f"keyframe_{keyframe.removeprefix('k')}"
            / "data/disparity"
        ).glob("*.png")
    )
    return paths[index]


def frame_rows(
    data_root: Path,
    cache_root: Path,
    clips: list[str],
) -> list[tuple[str, int, Path, Path, Path]]:
    rows = []
    for clip in clips:
        for promoted_path in sorted(
            (cache_root / "promoted" / clip).glob("evidence_*.npz")
        ):
            index = int(promoted_path.stem.rsplit("_", 1)[1])
            rows.append(
                (
                    clip,
                    index,
                    promoted_path,
                    cache_root / "expert" / clip / promoted_path.name,
                    gt_path(data_root, clip, index),
                )
            )
    return rows


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as arrays:
        return {
            key: arrays[key].astype(np.float32)
            for key in ("disparity", "vda", "correlation", "update")
        }


def to_tensor(array: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(array)).to(device)


def load_frame(
    promoted_path: Path,
    expert_path: Path,
    target_path: Path,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    promoted_arrays = load_npz(promoted_path)
    expert_arrays = load_npz(expert_path)
    promoted_evidence = to_tensor(
        np.concatenate(
            [
                promoted_arrays["vda"],
                promoted_arrays["correlation"],
                promoted_arrays["update"],
            ]
        ),
        device,
    )[None]
    expert_evidence = to_tensor(
        np.concatenate(
            [
                expert_arrays["vda"],
                expert_arrays["correlation"],
                expert_arrays["update"],
            ]
        ),
        device,
    )[None]
    expert_evidence = F.interpolate(
        expert_evidence,
        size=promoted_evidence.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    evidence = torch.cat((promoted_evidence, expert_evidence), dim=1)
    if evidence.shape[1] != 576:
        raise RuntimeError(f"Expected 576 evidence channels, got {evidence.shape}")

    promoted = to_tensor(promoted_arrays["disparity"], device)[None, None]
    expert = to_tensor(expert_arrays["disparity"], device)[None, None]
    target = to_tensor(
        cv2.imread(str(target_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
        / 128.0,
        device,
    )[None, None]
    valid = (
        (target > 0)
        & torch.isfinite(promoted)
        & (promoted > 0)
        & torch.isfinite(expert)
        & (expert > 0)
    )
    return evidence, promoted, expert, target, valid


def native_bounds(
    start: int,
    length: int,
    evidence_size: int,
    native_size: int,
) -> tuple[int, int]:
    return (
        round(start * native_size / evidence_size),
        round((start + length) * native_size / evidence_size),
    )


def metric_row(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> dict[str, float]:
    error = (prediction[valid] - target[valid]).abs()
    return {
        "epe_px": float(error.mean()),
        "bad1_pct": float((error > 1.0).float().mean() * 100.0),
        "bad2_pct": float((error > 2.0).float().mean() * 100.0),
    }


def mean_rows(rows: list[dict], keys=METRICS) -> dict[str, float]:
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in keys
    }


def train_model(
    rows: list[tuple[str, int, Path, Path, Path]],
    steps: int,
    seed: int,
    device: torch.device,
) -> tuple[InternalEvidenceGate, list[dict]]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = InternalEvidenceGate().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    history = []
    model.train()
    for step in range(1, steps + 1):
        clip, index, promoted_path, expert_path, target_path = random.choice(rows)
        evidence, promoted, expert, target, valid = load_frame(
            promoted_path,
            expert_path,
            target_path,
            device,
        )
        evidence_height, evidence_width = evidence.shape[-2:]
        top = random.randint(0, evidence_height - PATCH_HEIGHT)
        left = random.randint(0, evidence_width - PATCH_WIDTH)
        evidence_patch = evidence[
            :,
            :,
            top : top + PATCH_HEIGHT,
            left : left + PATCH_WIDTH,
        ]
        native_top, native_bottom = native_bounds(
            top, PATCH_HEIGHT, evidence_height, target.shape[-2]
        )
        native_left, native_right = native_bounds(
            left, PATCH_WIDTH, evidence_width, target.shape[-1]
        )
        native_crop = (
            slice(None),
            slice(None),
            slice(native_top, native_bottom),
            slice(native_left, native_right),
        )
        weight = F.interpolate(
            model(evidence_patch),
            size=(native_bottom - native_top, native_right - native_left),
            mode="bilinear",
            align_corners=False,
        )
        fused = (
            promoted[native_crop]
            + weight * (expert[native_crop] - promoted[native_crop])
        )
        crop_valid = valid[native_crop]
        loss = F.smooth_l1_loss(fused[crop_valid], target[native_crop][crop_valid])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == steps:
            row = {
                "step": step,
                "clip": clip,
                "frame": index,
                "smooth_l1": float(loss.detach()),
                "mean_weight": float(weight.detach().mean()),
            }
            history.append(row)
            print(json.dumps(row), flush=True)
    return model.eval(), history


@torch.inference_mode()
def evaluate(
    model: InternalEvidenceGate,
    rows: list[tuple[str, int, Path, Path, Path]],
    device: torch.device,
) -> dict:
    clip_rows: dict[str, dict[str, list[dict]]] = {}
    for clip, _, promoted_path, expert_path, target_path in rows:
        evidence, promoted, expert, target, valid = load_frame(
            promoted_path,
            expert_path,
            target_path,
            device,
        )
        weight = F.interpolate(
            model(evidence),
            size=target.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        fusion = promoted + weight * (expert - promoted)
        if clip not in clip_rows:
            clip_rows[clip] = {
                "promoted": [],
                "expert": [],
                "fusion": [],
                "mean_weight": [],
            }
        clip_rows[clip]["promoted"].append(metric_row(promoted, target, valid))
        clip_rows[clip]["expert"].append(metric_row(expert, target, valid))
        clip_rows[clip]["fusion"].append(metric_row(fusion, target, valid))
        clip_rows[clip]["mean_weight"].append({"value": float(weight.mean())})

    per_clip = {}
    for clip, values in clip_rows.items():
        per_clip[clip] = {
            branch: mean_rows(values[branch])
            for branch in ("promoted", "expert", "fusion")
        }
        per_clip[clip]["mean_weight"] = mean_rows(
            values["mean_weight"], keys=("value",)
        )["value"]
        print(f"Evaluated {clip}", flush=True)
    overall = {
        branch: mean_rows([row[branch] for row in per_clip.values()])
        for branch in ("promoted", "expert", "fusion")
    }
    return {"overall": overall, "per_clip": per_clip}


def train_fold(args: argparse.Namespace) -> None:
    if args.data_root is None or args.held_dataset is None or args.checkpoint is None:
        raise ValueError("train-fold requires data_root, held_dataset, and checkpoint")
    clips = source_clips(args.cache_root)
    train_clips = [
        clip for clip in clips if dataset_id(clip) != args.held_dataset
    ]
    held_clips = [
        clip for clip in clips if dataset_id(clip) == args.held_dataset
    ]
    device = torch.device(f"cuda:{args.gpu}")
    model, history = train_model(
        frame_rows(args.data_root, args.cache_root, train_clips),
        args.steps,
        args.seed,
        device,
    )
    result = evaluate(
        model,
        frame_rows(args.data_root, args.cache_root, held_clips),
        device,
    )
    result.update(
        {
            "held_dataset": args.held_dataset,
            "train_clips": train_clips,
            "held_clips": held_clips,
            "steps": args.steps,
            "seed": args.seed,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "history": history,
        }
    )
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict()}, args.checkpoint)
    result["checkpoint"] = str(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


def aggregate(args: argparse.Namespace) -> None:
    if args.fold_dir is None:
        raise ValueError("aggregate requires fold_dir")
    folds = [
        json.loads((args.fold_dir / f"held_d{dataset}.json").read_text())
        for dataset in range(1, 8)
    ]
    per_clip = {}
    for fold in folds:
        per_clip.update(fold["per_clip"])
    overall = {
        branch: mean_rows([row[branch] for row in per_clip.values()])
        for branch in ("promoted", "expert", "fusion")
    }
    counts = {
        reference: {
            metric: sum(
                row["fusion"][metric] < row[reference][metric]
                for row in per_clip.values()
            )
            for metric in METRICS
        }
        for reference in ("promoted", "expert")
    }
    for reference in counts:
        counts[reference]["all_three"] = sum(
            all(
                row["fusion"][metric] < row[reference][metric]
                for metric in METRICS
            )
            for row in per_clip.values()
        )
    overall_beats_both = all(
        overall["fusion"][metric] < overall[reference][metric]
        for reference in ("promoted", "expert")
        for metric in METRICS
    )
    accepted = overall_beats_both and counts["promoted"]["all_three"] >= 18
    output = {
        "protocol": {
            "status": "seed0_fixed_1000_step_dataset_lodo",
            "datasets": list(range(1, 8)),
            "target_datasets8_9_used": False,
            "evidence": (
                "promoted and expert native VDA32, correlation128, and "
                "recurrent-update128 tensors; no handcrafted features"
            ),
            "head": (
                "concat576 -> Conv1x1(576,32) -> GroupNorm(8,32) -> GELU "
                "-> Conv3x3(32,1,pad1) -> sigmoid"
            ),
            "loss": "SmoothL1(fused disparity, GT) only",
            "optimizer": {
                "name": "AdamW",
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
            },
            "steps_per_fold": 1000,
            "evidence_patch": [PATCH_HEIGHT, PATCH_WIDTH],
            "native_patch": [256, 384],
            "seed": 0,
        },
        "folds": {
            f"dataset{fold['held_dataset']}": fold
            for fold in folds
        },
        "overall": overall,
        "per_clip": per_clip,
        "improved_clip_counts": counts,
        "acceptance": {
            "overall_beats_promoted_and_expert_all_three": overall_beats_both,
            "at_least_18_of_24_all_three_vs_promoted": (
                counts["promoted"]["all_three"] >= 18
            ),
            "accepted": accepted,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        json.dumps(
            {"overall": overall, "counts": counts, "accepted": accepted},
            indent=2,
        )
    )


def main() -> None:
    args = parse_args()
    if args.mode == "train-fold":
        train_fold(args)
    else:
        aggregate(args)


if __name__ == "__main__":
    main()
