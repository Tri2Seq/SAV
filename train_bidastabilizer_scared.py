"""Fine-tune the official BiDAStabilizer on cached SCARED disparities."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_root", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--split_file", type=Path, required=True)
    parser.add_argument("--bidavideo_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--sample_len", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def numeric_key(path: Path) -> int:
    return int(path.stem.split("_")[-1])


def load_clip(
    keyframe_dir: Path,
    cache_dir: Path,
    max_frames: int = 20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    image_paths = sorted(
        (keyframe_dir / "data" / "left_rectified").glob("*.png"),
        key=numeric_key,
    )[:max_frames]
    target_paths = sorted(
        (keyframe_dir / "data" / "disparity").glob("*.png"),
        key=numeric_key,
    )[:max_frames]
    prediction_paths = sorted(
        cache_dir.glob("disparity_*.npy"),
        key=numeric_key,
    )[:max_frames]

    predictions = [
        torch.from_numpy(np.load(path).squeeze()).float()[None]
        for path in prediction_paths
    ]
    height, width = predictions[0].shape[-2:]
    native = cv2.imread(str(image_paths[0]))
    native_width = native.shape[1]
    images = []
    targets = []
    for image_path, target_path in zip(image_paths, target_paths):
        image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
        images.append(torch.from_numpy(image).permute(2, 0, 1).float())
        target = cv2.imread(str(target_path), cv2.IMREAD_UNCHANGED).astype(
            np.float32
        ) / 128.0
        target = cv2.resize(
            target,
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )
        targets.append(torch.from_numpy(target * width / native_width)[None])
    return (
        torch.stack(images),
        torch.stack(predictions),
        torch.stack(targets),
    )


def main() -> None:
    args = parse_args()
    cache_root = args.cache_root.resolve()
    data_root = args.data_root.resolve()
    split_file = args.split_file.resolve()
    bidavideo_root = args.bidavideo_root.resolve()
    checkpoint = args.checkpoint.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(
        json.dumps(vars(args), default=str, indent=2) + "\n"
    )

    sys.path.insert(0, str(bidavideo_root.parent))
    os.chdir(bidavideo_root)
    from bidavideo.models.core.bidastabilizer import BiDAStabilizer

    clips = []
    for line in split_file.read_text().splitlines():
        dataset, keyframe = map(int, re.findall(r"\d+", line))
        clips.append(
            load_clip(
                data_root / f"dataset_{dataset}" / f"keyframe_{keyframe}",
                cache_root / f"d{dataset}_k{keyframe}",
            )
        )

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    stabilizer = BiDAStabilizer().cuda()
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    stabilizer.load_state_dict(state.get("model", state), strict=True)
    stabilizer.train()
    stabilizer.raft.requires_grad_(False)
    stabilizer.raft.eval()
    parameters = [
        parameter
        for name, parameter in stabilizer.named_parameters()
        if not name.startswith("raft.")
    ]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-5)

    for step in range(1, args.steps + 1):
        video, disparity, target = random.choice(clips)
        start = random.randrange(0, len(video) - args.sample_len + 1)
        video = video[start : start + args.sample_len].cuda()
        disparity = disparity[start : start + args.sample_len].cuda()
        target = target[start : start + args.sample_len].cuda()

        optimizer.zero_grad(set_to_none=True)
        prediction = stabilizer.forward(
            video[None],
            disparity[None],
        )[:, 0].abs()
        valid = target > 0
        loss = (prediction[valid] - target[valid]).abs().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        print(
            json.dumps(
                {
                    "step": step,
                    "loss": float(loss.detach()),
                    "input_epe": float(
                        (prediction.detach()[valid] - target[valid]).abs().mean()
                    ),
                }
            ),
            flush=True,
        )

    torch.save(
        {"model": stabilizer.state_dict(), "steps": args.steps},
        output_dir / f"model_{args.steps:06d}.pth",
    )


if __name__ == "__main__":
    main()
