"""Fine-tune only the LAS2-H recurrent tail on source SCARED clips."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


class ScaredPairs(Dataset):
    def __init__(self, root: Path, clips: list[str], max_frames: int) -> None:
        self.samples = []
        for clip in clips:
            data = root / clip / "data"
            left = sorted((data / "left_rectified").glob("*.png"))[:max_frames]
            right = sorted((data / "right_rectified").glob("*.png"))[:max_frames]
            disparity = sorted((data / "disparity").glob("*.png"))[:max_frames]
            if not left or not (len(left) == len(right) == len(disparity)):
                raise RuntimeError(
                    f"{clip}: left/right/disparity counts are "
                    f"{len(left)}/{len(right)}/{len(disparity)}"
                )
            self.samples.extend(zip(left, right, disparity))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        left_path, right_path, disparity_path = self.samples[index]
        left = cv2.cvtColor(cv2.imread(str(left_path)), cv2.COLOR_BGR2RGB)
        right = cv2.cvtColor(cv2.imread(str(right_path)), cv2.COLOR_BGR2RGB)
        disparity = (
            cv2.imread(str(disparity_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
            / 128.0
        )
        native_height, native_width = disparity.shape
        height, width = 512, 640
        left = cv2.resize(left, (width, height), cv2.INTER_LINEAR)
        right = cv2.resize(right, (width, height), cv2.INTER_LINEAR)
        native_valid = np.isfinite(disparity) & (disparity > 0)
        weighted_disparity = cv2.resize(
            np.where(native_valid, disparity, 0.0),
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )
        support = cv2.resize(
            native_valid.astype(np.float32),
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )
        disparity = weighted_disparity / np.maximum(support, 1e-6)
        disparity *= width / native_width
        valid = cv2.resize(
            native_valid.astype(np.uint8),
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        valid &= np.isfinite(disparity) & (disparity > 0) & (disparity < 192)
        return (
            torch.from_numpy(left.copy()).permute(2, 0, 1).float(),
            torch.from_numpy(right.copy()).permute(2, 0, 1).float(),
            torch.from_numpy(disparity.copy()).float(),
            torch.from_numpy(valid),
        )


def recurrent_parameters(model: torch.nn.Module):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = (
        model.cnet,
        model.cam,
        model.sam,
        model.update_block,
        model.stem_2,
        model.spx_2_gru,
        model.spx_gru,
    )
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad_(True)
    return [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]


def main() -> None:
    args = parse_args()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    sys.path.insert(0, str(args.source.resolve()))
    from core.models import build_model, load_model_weights

    device = torch.device(f"cuda:{args.gpu}")
    model = build_model(
        "las2",
        model_size="h",
        fnet_pretrained=False,
        max_disp=192,
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    load_model_weights(model, checkpoint, strict=True)
    model = model.to(device).eval()
    parameters = recurrent_parameters(model)

    dataset = ScaredPairs(args.data_root, args.clips, args.max_frames)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        drop_last=True,
        persistent_workers=True,
        generator=torch.Generator().manual_seed(0),
    )
    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=args.steps,
        pct_start=0.05,
    )
    iterator = iter(loader)
    weights = (1.0, 0.9, 0.81, 0.729)
    for step in range(1, args.steps + 1):
        try:
            left, right, target, valid = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            left, right, target, valid = next(iterator)
        left = left.to(device, non_blocking=True)
        right = right.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            predictions = model(left, right, max_disp=192, test_mode=False)
            loss = sum(
                weight * (prediction[:, 0] - target).abs()[valid].mean()
                for weight, prediction in zip(weights, predictions[:4])
            ) / sum(weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 50 == 0:
            print(f"step={step} loss={loss.item():.6f}", flush=True)

    protocol = {
        "dataset": "SCARED source datasets1-3",
        "clips": args.clips,
        "samples": len(dataset),
        "steps": args.steps,
        "seed": 0,
        "trainable_parameters": sum(p.numel() for p in parameters),
        "train_scope": "LAS2-H recurrent tail; fnet and cost_agg frozen",
        "input_resolution": [512, 640],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "protocol": protocol}, args.output)
    args.output.with_suffix(".json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    main()
