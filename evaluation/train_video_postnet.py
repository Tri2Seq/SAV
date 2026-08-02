"""Train a constrained three-hypothesis PostNet for stereo video disparity.

The network cannot synthesize an unconstrained disparity.  It predicts a
per-pixel convex combination of the frozen current-frame stereo estimate, a
causal temporal-consensus estimate, and a stereo-endpoint transport estimate.
All inference features come from the rectified left/right video.
"""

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

from evaluate_fast_bida_selector import projection
from train_spatial_mixture_gate import Block, gradient_magnitude, mean_rows


class VideoPostNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc1 = Block(17, 24)
        self.enc2 = Block(24, 48)
        self.bottleneck = Block(48, 96)
        self.dec2 = Block(96 + 48, 48)
        self.dec1 = Block(48 + 24, 24)
        self.output = nn.Conv2d(24, 3, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        first = self.enc1(inputs)
        second = self.enc2(F.avg_pool2d(first, 2))
        hidden = self.bottleneck(F.avg_pool2d(second, 2))
        hidden = F.interpolate(
            hidden, size=second.shape[-2:], mode="bilinear", align_corners=False
        )
        hidden = self.dec2(torch.cat((hidden, second), dim=1))
        hidden = F.interpolate(
            hidden, size=first.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.output(self.dec1(torch.cat((hidden, first), dim=1)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--current_root", type=Path, required=True)
    parser.add_argument("--consensus_root", type=Path, required=True)
    parser.add_argument("--endpoint_root", type=Path, required=True)
    parser.add_argument("--evidence_root", type=Path, required=True)
    parser.add_argument("--target_data_root", type=Path, required=True)
    parser.add_argument("--target_current_root", type=Path, required=True)
    parser.add_argument("--target_consensus_root", type=Path, required=True)
    parser.add_argument("--target_endpoint_root", type=Path, required=True)
    parser.add_argument("--target_evidence_root", type=Path, required=True)
    parser.add_argument("--target_output_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--load_checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--crop_height", type=int, default=256)
    parser.add_argument("--crop_width", type=int, default=384)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--cache_training_frames", action="store_true")
    parser.add_argument("--train_frames_per_clip", type=int, default=20)
    return parser.parse_args()


def clip_names(root: Path) -> list[str]:
    return sorted(path.name for path in root.iterdir() if path.is_dir())


def frame_rows(
    data_root: Path, current_root: Path, max_frames: int = 20
) -> list[tuple]:
    rows = []
    for clip in clip_names(current_root):
        dataset, keyframe = clip.split("_")
        data = (
            data_root
            / f"dataset_{dataset.removeprefix('d')}"
            / f"keyframe_{keyframe.removeprefix('k')}"
            / "data"
        )
        left = sorted((data / "left_rectified").glob("*.png"))[:max_frames]
        right = sorted((data / "right_rectified").glob("*.png"))[:max_frames]
        target = sorted((data / "disparity").glob("*.png"))[:max_frames]
        count = min(len(left), len(right), len(target))
        for index in range(count):
            rows.append((clip, index, left[index], right[index], target[index]))
    return rows


def load_gray(path: Path, device: torch.device) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise IOError(f"Could not read {path}")
    return torch.from_numpy(image.astype(np.float32) / 255.0).to(device)[None, None]


@torch.no_grad()
def build_inputs(
    row: tuple,
    current_root: Path,
    consensus_root: Path,
    endpoint_root: Path,
    evidence_root: Path,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    clip, index, left_path, right_path, target_path = row
    left = load_gray(left_path, device)
    right = load_gray(right_path, device)
    roots = (current_root, consensus_root, endpoint_root)
    candidates = torch.stack(
        [
            torch.from_numpy(
                np.load(root / clip / f"disparity_{index:05d}.npy").astype(
                    np.float32
                )
            ).to(device)
            for root in roots
        ],
        dim=0,
    )[None]
    target = torch.from_numpy(
        cv2.imread(str(target_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
        / 128.0
    ).to(device)[None, None]
    width = candidates.shape[-1]

    photo = []
    for candidate in candidates[0]:
        grid, visible, _ = projection(candidate)
        warped = F.grid_sample(
            right, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        photo.append((left - warped).abs() * visible[None, None])
    pairwise = [
        (candidates[:, first : first + 1] - candidates[:, second : second + 1]).abs()
        for first, second in ((0, 1), (0, 2), (1, 2))
    ]
    gradients = [
        gradient_magnitude(candidates[:, index : index + 1])
        for index in range(3)
    ]
    evidence = [
        torch.from_numpy(
            np.load(evidence_root / clip / f"{name}_{index:05d}.npy").astype(
                np.float32
            )
        ).to(device)[None, None]
        for name in (
            "confidence",
            "left_cycle",
            "right_cycle",
            "vertical_error",
        )
    ]
    confidence = evidence[0]
    mechanism_features = [
        confidence,
        confidence * torch.exp(-evidence[1] / 1.5),
        confidence * torch.exp(-evidence[2] / 1.5),
        confidence * torch.exp(-evidence[3]),
    ]
    features = torch.cat(
        [candidates / width]
        + [value / width for value in pairwise]
        + [value / width for value in gradients]
        + [left]
        + photo
        + mechanism_features,
        dim=1,
    )
    valid = (
        (target > 0)
        & torch.isfinite(candidates).all(dim=1, keepdim=True)
        & (candidates > 0).all(dim=1, keepdim=True)
    )
    return features, candidates, target, valid


def fuse(logits: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    return (torch.softmax(logits, dim=1) * candidates).sum(dim=1, keepdim=True)


def loss_fn(
    logits: torch.Tensor,
    candidates: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    prediction = fuse(logits, candidates)
    error = (prediction - target).abs()
    smooth = F.smooth_l1_loss(prediction[valid], target[valid])
    oracle = (candidates - target).abs().argmin(dim=1)
    selection = F.cross_entropy(logits, oracle, reduction="none")[valid[:, 0]].mean()
    soft_bad = (
        torch.sigmoid((error[valid] - 1.0) / 0.25).mean()
        + torch.sigmoid((error[valid] - 2.0) / 0.25).mean()
    )
    loss = smooth + 0.1 * selection + 0.1 * soft_bad
    return loss, {
        "loss": float(loss.detach()),
        "smooth_l1": float(smooth.detach()),
        "oracle_ce": float(selection.detach()),
        "soft_bad_sum": float(soft_bad.detach()),
    }


def metric_row(
    prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor
) -> dict[str, float]:
    error = (prediction[valid] - target[valid]).abs()
    return {
        "epe_px": float(error.mean()),
        "bad1_pct": float((error > 1.0).float().mean() * 100.0),
        "bad2_pct": float((error > 2.0).float().mean() * 100.0),
    }


def train(args: argparse.Namespace, device: torch.device) -> tuple[nn.Module, list]:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = VideoPostNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    rows = frame_rows(
        args.data_root, args.current_root, args.train_frames_per_clip
    )
    cached = None
    if args.cache_training_frames:
        cached = [
            tuple(
                tensor.cpu()
                for tensor in build_inputs(
                    row,
                    args.current_root,
                    args.consensus_root,
                    args.endpoint_root,
                    args.evidence_root,
                    device,
                )
            )
            for row in rows
        ]
        print(f"Cached {len(cached)} training frames in memory", flush=True)

    history = []
    model.train()
    for step in range(1, args.steps + 1):
        index = random.randrange(len(rows))
        tensors = (
            cached[index]
            if cached is not None
            else build_inputs(
                rows[index],
                args.current_root,
                args.consensus_root,
                args.endpoint_root,
                args.evidence_root,
                device,
            )
        )
        features, candidates, target, valid = tensors
        height, width = target.shape[-2:]
        top = random.randint(0, height - args.crop_height)
        left = random.randint(0, width - args.crop_width)
        crop = (
            slice(None),
            slice(None),
            slice(top, top + args.crop_height),
            slice(left, left + args.crop_width),
        )
        features, candidates, target, valid = [
            tensor[crop].to(device) for tensor in tensors
        ]
        logits = model(features)
        loss, log = loss_fn(logits, candidates, target, valid)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            log["step"] = step
            history.append(log)
            print(json.dumps(log), flush=True)
    return model.eval(), history


@torch.inference_mode()
def evaluate(
    model: nn.Module, args: argparse.Namespace, device: torch.device
) -> dict:
    per_clip: dict[str, dict] = {}
    args.target_output_root.mkdir(parents=True, exist_ok=True)
    rows = frame_rows(args.target_data_root, args.target_current_root)
    for clip in clip_names(args.target_current_root):
        metrics = {name: [] for name in ("current", "consensus", "endpoint", "fusion")}
        clip_rows = [row for row in rows if row[0] == clip]
        output_dir = args.target_output_root / clip
        output_dir.mkdir(parents=True, exist_ok=True)
        for row in clip_rows:
            features, candidates, target, valid = build_inputs(
                row,
                args.target_current_root,
                args.target_consensus_root,
                args.target_endpoint_root,
                args.target_evidence_root,
                device,
            )
            prediction = fuse(model(features), candidates)
            for index, name in enumerate(("current", "consensus", "endpoint")):
                metrics[name].append(
                    metric_row(candidates[:, index : index + 1], target, valid)
                )
            metrics["fusion"].append(metric_row(prediction, target, valid))
            np.save(
                output_dir / f"disparity_{row[1]:05d}.npy",
                prediction[0, 0].cpu().numpy().astype(np.float32),
            )
        per_clip[clip] = {
            name: mean_rows(values) for name, values in metrics.items()
        }
        print(f"Evaluated {clip}", flush=True)
    overall = {
        name: mean_rows([values[name] for values in per_clip.values()])
        for name in ("current", "consensus", "endpoint", "fusion")
    }
    return {"overall": overall, "per_clip": per_clip}


def main() -> None:
    args = parse_args()
    device = torch.device(f"cuda:{args.gpu}")
    if args.load_checkpoint is None:
        model, history = train(args, device)
    else:
        model = VideoPostNet().to(device).eval()
        state = torch.load(args.load_checkpoint, map_location="cpu")
        model.load_state_dict(state.get("model", state), strict=True)
        history = []
    result = evaluate(model, args, device)
    result.update(
        {
            "protocol": {
                "train_datasets": "SCARED datasets1-5 only",
                "target_role": "development validation",
                "seed": args.seed,
                "steps": args.steps,
                "deployment_input": "rectified left/right video only",
                "output_constraint": "pixelwise convex combination of three video-derived disparities",
            },
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "history": history,
        }
    )
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict()}, args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
