"""Minimal supervised SCARED fine-tuning for the official BiDAStabilizer."""

from __future__ import annotations

import argparse
import os
import random
import sys
from itertools import chain
from pathlib import Path

import cv2
import numpy as np
import torch


BIDA_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/bidavideo"
)
SCARED_DISPARITY_SCALE = 128.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--disparity_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--save_steps", type=int, nargs="+", default=[100, 200])
    parser.add_argument("--sequence_length", type=int, default=5)
    parser.add_argument("--crops_per_clip", type=int, default=2)
    parser.add_argument("--crop_height", type=int, default=192)
    parser.add_argument("--crop_width", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def load_crop(
    keyframe_dir: Path,
    disparity_dir: Path,
    start: int,
    length: int,
    crop_height: int,
    crop_width: int,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    left_paths = sorted((keyframe_dir / "data/left_rectified").glob("*.png"))
    gt_paths = sorted((keyframe_dir / "data/disparity").glob("*.png"))
    input_paths = sorted(disparity_dir.glob("disparity_*.npy"))

    image = cv2.imread(str(left_paths[start]), cv2.IMREAD_COLOR)
    height, width = image.shape[:2]
    top = rng.randrange(height - crop_height + 1)
    left = rng.randrange(width - crop_width + 1)
    crop = np.s_[top : top + crop_height, left : left + crop_width]

    images = []
    disparities = []
    targets = []
    masks = []
    for offset in range(start, start + length):
        image = cv2.imread(str(left_paths[offset]), cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image[crop], cv2.COLOR_BGR2RGB)
        disparity = np.load(input_paths[offset]).astype(np.float32)[crop]
        target = (
            cv2.imread(str(gt_paths[offset]), cv2.IMREAD_UNCHANGED).astype(
                np.float32
            )[crop]
            / SCARED_DISPARITY_SCALE
        )
        images.append(torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1))
        disparities.append(torch.from_numpy(disparity)[None])
        targets.append(torch.from_numpy(target)[None])
        masks.append(torch.from_numpy((target > 0) & np.isfinite(target))[None])

    return (
        torch.stack(images),
        torch.stack(disparities),
        torch.stack(targets),
        torch.stack(masks),
    )


def build_training_crops(args: argparse.Namespace) -> list[tuple[torch.Tensor, ...]]:
    rng = random.Random(args.seed)
    samples = []
    for dataset_id in range(1, 6):
        directories = chain(
            args.disparity_root.glob(f"d{dataset_id}k*"),
            args.disparity_root.glob(f"d{dataset_id}_k*"),
        )
        for disparity_dir in sorted(directories):
            keyframe_id = int(disparity_dir.name.replace("_", "").split("k")[1])
            keyframe_dir = (
                args.data_root
                / f"dataset_{dataset_id}"
                / f"keyframe_{keyframe_id}"
            )
            frame_count = len(list(disparity_dir.glob("disparity_*.npy")))
            max_start = frame_count - args.sequence_length
            if max_start < 0:
                continue
            starts = np.linspace(
                0, max_start, args.crops_per_clip, dtype=np.int64
            ).tolist()
            for start in starts:
                samples.append(
                    load_crop(
                        keyframe_dir,
                        disparity_dir,
                        start,
                        args.sequence_length,
                        args.crop_height,
                        args.crop_width,
                        rng,
                    )
                )
    if not samples:
        raise RuntimeError("No cached SCARED training clips found")
    return samples


def main() -> None:
    args = parse_args()
    args.data_root = args.data_root.resolve()
    args.disparity_root = args.disparity_root.resolve()
    args.checkpoint = args.checkpoint.resolve()
    args.output_dir = args.output_dir.resolve()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    samples = build_training_crops(args)
    print(
        f"Loaded {len(samples)} fixed crops from dataset1-5: "
        f"T={args.sequence_length}, size={args.crop_height}x{args.crop_width}",
        flush=True,
    )

    sys.path.insert(0, str(BIDA_ROOT.parent))
    os.chdir(BIDA_ROOT)
    from bidavideo.models.core.bidastabilizer import BiDAStabilizer

    model = BiDAStabilizer().cuda()
    state = torch.load(args.checkpoint, map_location="cpu")
    state = state.get("model", state)
    state = {
        key.removeprefix("module."): value for key, value in state.items()
    }
    model.load_state_dict(state, strict=True)

    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not name.startswith("raft."))
    model.train()
    model.raft.eval()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
    print(
        f"Training {sum(parameter.numel() for parameter in trainable):,} "
        "non-RAFT parameters",
        flush=True,
    )

    order_rng = random.Random(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_steps = set(args.save_steps)
    for step in range(1, args.steps + 1):
        video, disparity, target, valid = samples[order_rng.randrange(len(samples))]
        video = video.cuda(non_blocking=True).float()
        disparity = disparity.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)
        valid = valid.cuda(non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        output = -model(video[None], -disparity[None])[:, 0]
        loss = (output[valid] - target[valid]).abs().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()

        if step == 1 or step % 10 == 0:
            print(
                f"step={step:04d} loss_epe_px={loss.item():.6f} "
                f"max_memory_gib={torch.cuda.max_memory_allocated() / 2**30:.2f}",
                flush=True,
            )
        if step in save_steps or step == args.steps:
            output_path = args.output_dir / f"step_{step:04d}.pth"
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "args": vars(args),
                },
                output_path,
            )
            print(f"Saved {output_path}", flush=True)


if __name__ == "__main__":
    main()
