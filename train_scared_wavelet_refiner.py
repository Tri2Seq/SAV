"""Train the RRESM wavelet refiner on cached SAV predictions and VDA features."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stereoanyvideo.models.core.wavelet_refinement import WTRefine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_root", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--crop_size", type=int, nargs=2, default=(256, 512))
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def collect_records(cache_root: Path, data_root: Path) -> list[tuple[Path, ...]]:
    records = []
    for clip_dir in sorted(cache_root.iterdir()):
        if not clip_dir.is_dir():
            continue
        dataset, keyframe = clip_dir.name.split("_")
        target_paths = sorted(
            (
                data_root
                / f"dataset_{dataset.removeprefix('d')}"
                / f"keyframe_{keyframe.removeprefix('k')}"
                / "data"
                / "disparity"
            ).glob("*.png")
        )
        feature_paths = sorted(clip_dir.glob("vda_feature_*.npy"))
        prediction_paths = sorted(clip_dir.glob("disparity_*.npy"))
        records.extend(zip(feature_paths, prediction_paths, target_paths))
    if not records:
        raise RuntimeError("No cached feature/prediction/target triples found")
    return records


def load_crop(
    record: tuple[Path, ...],
    crop_size: tuple[int, int],
    rng: random.Random,
) -> tuple[torch.Tensor, ...]:
    feature_path, prediction_path, target_path = record
    feature = torch.from_numpy(np.load(feature_path).astype(np.float32))
    prediction_native = torch.from_numpy(
        np.load(prediction_path).astype(np.float32).squeeze()
    )
    target_native = torch.from_numpy(
        cv2.imread(str(target_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
        / 128.0
    )
    input_size = (feature.shape[-2] * 4, feature.shape[-1] * 4)
    native_to_input = input_size[1] / prediction_native.shape[-1]
    prediction = F.interpolate(
        prediction_native[None, None],
        size=input_size,
        mode="bilinear",
        align_corners=False,
    )[0, 0] * native_to_input
    native_valid = (target_native > 0).float()
    target_weight = F.interpolate(
        native_valid[None, None],
        size=input_size,
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    target = F.interpolate(
        (target_native * native_valid)[None, None],
        size=input_size,
        mode="bilinear",
        align_corners=False,
    )[0, 0] / target_weight.clamp_min(1e-6)
    target *= native_to_input
    valid = target_weight > 0.999

    crop_height, crop_width = crop_size
    y = 4 * rng.randrange((input_size[0] - crop_height) // 4 + 1)
    x = 4 * rng.randrange((input_size[1] - crop_width) // 4 + 1)
    feature = feature[
        :,
        y // 4 : (y + crop_height) // 4,
        x // 4 : (x + crop_width) // 4,
    ]
    return (
        feature,
        prediction[y : y + crop_height, x : x + crop_width],
        target[y : y + crop_height, x : x + crop_width],
        valid[y : y + crop_height, x : x + crop_width],
    )


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    records = collect_records(args.cache_root, args.data_root)
    model = WTRefine().cuda().train()
    torch.nn.init.zeros_(model.outproj[0].weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)

    for step in range(1, args.steps + 1):
        feature, prediction, target, valid = load_crop(
            records[rng.randrange(len(records))],
            tuple(args.crop_size),
            rng,
        )
        feature = feature[None].cuda()
        prediction = prediction[None].cuda()
        target = target[None].cuda()
        valid = valid[None].cuda()
        refined = model(feature, prediction)
        loss = (refined[valid] - target[valid]).abs().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 100 == 0:
            print(json.dumps({"step": step, "loss": float(loss)}), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "config": {
                "source": "RRESM WTRefine",
                "steps": args.steps,
                "lr": args.lr,
                "crop_size": args.crop_size,
                "seed": args.seed,
            },
        },
        args.output,
    )


if __name__ == "__main__":
    main()
