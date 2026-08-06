"""Train a zero-initialized invariant residual geometry volume for PPMStereo."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_ppm_invariant_corr import all_pairs, gradient, highpass, normalized
from probe_ppm_sparse_posterior import (
    DISPARITY_SCALE,
    RELEASED_CHECKPOINT_SHA256,
    file_sha256,
    load_model,
    predict_same_run,
    read_clip,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ppmstereo_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--train_manifest", type=Path, required=True)
    parser.add_argument("--val_manifest", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--window_cache", type=Path)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--learning_rate", type=float, default=0.02)
    parser.add_argument("--train_height", type=int, default=256)
    parser.add_argument("--train_frames", type=int, default=5)
    parser.add_argument("--train_iters", type=int, default=4)
    parser.add_argument(
        "--evidence",
        choices=(
            "cosine", "highpass", "gradient", "joint", "raw_scale",
            "gradient_shuffled",
        ),
        default="joint",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def clip_from_line(line: str) -> str:
    match = re.fullmatch(r"train/dataset([1-7])/keyframe(\d+)", line.strip())
    if match is None:
        raise ValueError(f"invalid or forbidden manifest entry: {line!r}")
    return f"d{match.group(1)}k{match.group(2)}"


def read_manifest(path: Path) -> list[str]:
    return [clip_from_line(line) for line in path.read_text().splitlines() if line]


class ResidualGeometry(nn.Module):
    """Three zero-initialized signed gates over variance-matched evidence."""

    def __init__(
        self, raw_scale: bool = False, shuffled_gradient: bool = False
    ) -> None:
        super().__init__()
        self.gates = nn.Parameter(torch.zeros(3))
        self.raw_scale = raw_scale
        self.shuffled_gradient = shuffled_gradient

    @staticmethod
    def variance_match(auxiliary: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
        auxiliary = auxiliary - auxiliary.mean(dim=-1, keepdim=True)
        return auxiliary * (
            raw.std(dim=-1, keepdim=True).clamp_min(1e-4)
            / auxiliary.std(dim=-1, keepdim=True).clamp_min(1e-4)
        )

    def forward(self, fmap1: torch.Tensor, fmap2: torch.Tensor) -> torch.Tensor:
        raw = all_pairs(fmap1.float(), fmap2.float())
        if self.raw_scale:
            return raw * (1.0 + self.gates[0])
        left_evidence = (normalized(fmap1), highpass(fmap1), gradient(fmap1))
        right_gradient = gradient(fmap2)
        if self.shuffled_gradient:
            right_gradient = torch.roll(right_gradient, shifts=1, dims=-2)
        right_evidence = (normalized(fmap2), highpass(fmap2), right_gradient)
        result = raw
        for gate, left, right in zip(
            self.gates, left_evidence, right_evidence
        ):
            auxiliary = all_pairs(left, right)
            result = result + gate * self.variance_match(auxiliary, raw)
        return result


def install_adapter(adapter: ResidualGeometry, root: Path) -> None:
    sys.path.insert(0, str(root))
    from models.core.corr import CorrBlock1D

    CorrBlock1D.corr = staticmethod(adapter.forward)


def clip_root(data_root: Path, clip: str) -> Path:
    dataset, keyframe = clip.split("k")
    dataset_id = int(dataset[1:])
    if dataset_id > 7:
        raise ValueError("datasets8--9 are locked final tests")
    return data_root / f"dataset_{dataset_id}" / f"keyframe_{int(keyframe)}" / "data"


def training_window(
    data_root: Path, clip: str, frames: int, height: int, rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    root = clip_root(data_root, clip)
    left_paths = sorted((root / "left_rectified").glob("*.png"))
    right_paths = sorted((root / "right_rectified").glob("*.png"))
    target_paths = sorted((root / "disparity").glob("*.png"))
    count = min(len(left_paths), len(right_paths), len(target_paths))
    if count < frames:
        raise RuntimeError(f"clip {clip} has only {count} frames")
    start = rng.randrange(count - frames + 1)
    indices = range(start, start + frames)
    native = cv2.imread(str(left_paths[start]), cv2.IMREAD_COLOR).shape[:2]
    width = round(native[1] * height / native[0])
    if height % 32 or width % 32:
        raise ValueError(f"training size must be divisible by 32: {height}x{width}")

    views = []
    for paths in (left_paths, right_paths):
        images = []
        for index in indices:
            image = cv2.imread(str(paths[index]), cv2.IMREAD_COLOR)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
            images.append(torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1))
        views.append(torch.stack(images).float())

    targets = []
    for index in indices:
        target = cv2.imread(str(target_paths[index]), cv2.IMREAD_UNCHANGED)
        target = target.astype(np.float32) / DISPARITY_SCALE
        target = cv2.resize(target, (width, height), interpolation=cv2.INTER_NEAREST)
        target *= width / native[1]
        targets.append(torch.from_numpy(target))
    target = torch.stack(targets)
    valid = torch.isfinite(target) & (target > 0)
    return views[0], views[1], target, valid


def train_step(
    model: nn.Module, adapter: ResidualGeometry, optimizer: torch.optim.Optimizer,
    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], iters: int,
    active_indices: tuple[int, ...],
) -> float:
    left, right, target, valid = (value.cuda() for value in batch)
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        prediction, _ = model(
            left[None], right[None], iters=iters, test_mode=True
        )
    prediction = prediction[0, :, 0].abs().float()
    loss = F.smooth_l1_loss(prediction[valid], target[valid], beta=1.0)
    loss.backward()
    inactive = [index for index in range(3) if index not in active_indices]
    adapter.gates.grad[inactive] = 0
    optimizer.step()
    if not torch.isfinite(adapter.gates).all():
        raise FloatingPointError("non-finite residual geometry gates")
    return float(loss)


@torch.inference_mode()
def full_validation(
    model: nn.Module, data_root: Path, clips: list[str]
) -> dict[str, object]:
    results = {}
    for clip in clips:
        left, right, targets, _ = read_clip(data_root, clip, 20, 512)
        prediction = predict_same_run(model, left, right, targets[0].shape, 20)
        frame_epe = []
        frame_bad2 = []
        for index, target in enumerate(targets):
            valid = np.isfinite(target) & (target > 0)
            error = np.abs(prediction[index] - target)[valid]
            frame_epe.append(error.mean())
            frame_bad2.append((error > 2).mean())
        results[clip] = {
            "epe": float(np.mean(frame_epe)),
            "bad2": float(np.mean(frame_bad2) * 100.0),
        }
    return {
        "clips": results,
        "macro": {
            key: float(np.mean([result[key] for result in results.values()]))
            for key in ("epe", "bad2")
        },
    }


def main() -> None:
    args = parse_args()
    if file_sha256(args.checkpoint) != RELEASED_CHECKPOINT_SHA256:
        raise ValueError("training requires the released PPMStereo checkpoint")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    train_clips = read_manifest(args.train_manifest)
    val_clips = read_manifest(args.val_manifest)
    if set(train_clips) & set(val_clips):
        raise ValueError("training and validation manifests overlap")

    adapter = ResidualGeometry(
        raw_scale=args.evidence == "raw_scale",
        shuffled_gradient=args.evidence == "gradient_shuffled",
    ).cuda()
    install_adapter(adapter, args.ppmstereo_root)
    model = load_model(args)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    optimizer = torch.optim.Adam(adapter.parameters(), lr=args.learning_rate)
    active_indices = {
        "cosine": (0,), "highpass": (1,), "gradient": (2,),
        "joint": (0, 1, 2),
        "raw_scale": (0,),
        "gradient_shuffled": (2,),
    }[args.evidence]
    windows = None
    if args.window_cache is not None:
        cached = torch.load(args.window_cache, map_location="cpu", weights_only=False)
        if cached["height"] != args.train_height or cached["frames"] != args.train_frames:
            raise ValueError("training window cache shape does not match arguments")
        if any(int(window["clip"][1]) > 7 for window in cached["windows"]):
            raise ValueError("training window cache contains a final-test dataset")
        windows = cached["windows"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    for step in range(1, args.steps + 1):
        if windows is None:
            clip = rng.choice(train_clips)
            batch = training_window(
                args.data_root, clip, args.train_frames, args.train_height, rng
            )
        else:
            window = rng.choice(windows)
            clip = window["clip"]
            batch = (
                window["left"].float(), window["right"].float(),
                window["target"].float(), window["valid"],
            )
        loss = train_step(
            model, adapter, optimizer,
            batch,
            args.train_iters,
            active_indices,
        )
        if step == 1 or step % 20 == 0:
            record = {
                "step": step,
                "loss": loss,
                "clip": clip,
                "gates": adapter.gates.detach().cpu().tolist(),
            }
            history.append(record)
            print(json.dumps(record), flush=True)
        if step % 100 == 0 or step == args.steps:
            torch.save(adapter.state_dict(), args.output_dir / f"step_{step}.pt")

    validation = full_validation(model, args.data_root, val_clips)
    summary = {
        "seed": args.seed,
        "steps": args.steps,
        "evidence": args.evidence,
        "train_clips": train_clips,
        "val_clips": val_clips,
        "gates": adapter.gates.detach().cpu().tolist(),
        "validation": validation,
        "history": history,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"final": summary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
