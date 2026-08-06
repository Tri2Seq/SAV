"""Fine-tune the trainable stereo modules of DEFOM-Stereo on SCARED."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_DEFOM_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/DEFOM-Stereo"
)
sys.path.insert(0, str(REPO_ROOT.parent))

from stereoanyvideo.datasets.endo_datasets import SCAREDDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--defom_root", type=Path, default=DEFAULT_DEFOM_ROOT)
    parser.add_argument(
        "--split_file",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/EndoDAV/"
            "splits/scared_video/train_files.txt"
        ),
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--crop_size", type=int, nargs=2, default=[256, 512])
    parser.add_argument("--train_iters", type=int, default=12)
    parser.add_argument("--scale_iters", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def model_args() -> argparse.Namespace:
    return argparse.Namespace(
        dinov2_encoder="vitl",
        idepth_scale=0.5,
        hidden_dims=[128, 128, 128],
        corr_implementation="reg",
        shared_backbone=False,
        corr_levels=2,
        corr_radius=4,
        scale_list=[0.125, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
        scale_corr_radius=2,
        n_downsample=2,
        context_norm="batch",
        n_gru_layers=3,
        mixed_precision=False,
    )


def read_split(path: Path) -> set[tuple[int, int]]:
    keys = set()
    for line in path.read_text().splitlines():
        match = re.search(r"dataset(\d+)/keyframe(\d+)", line)
        if match:
            keys.add((int(match.group(1)), int(match.group(2))))
    if not keys:
        raise ValueError(f"No SCARED sequence keys found in {path}")
    return keys


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(args: argparse.Namespace) -> DataLoader:
    augmentation = {
        "crop_size": args.crop_size,
        "min_scale": -0.1,
        "max_scale": 0.2,
        "do_flip": False,
        "yjitter": False,
        "saturation_range": [0.8, 1.2],
        "gamma": [0.9, 1.1],
    }
    dataset = SCAREDDataset(
        aug_params=augmentation,
        split="train",
        dataset_ids=[1, 2, 3, 4, 5],
        sample_len=1,
        only_first_n_samples=-1,
        sequence_keys=read_split(args.split_file),
    )
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(args.seed),
    )


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    sys.path.insert(0, str(args.defom_root))
    from core.defom_stereo import DEFOMStereo
    from utils.utils import sequence_loss

    model = DEFOMStereo(model_args())
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint.get("model", checkpoint), strict=True)
    model.cuda().train()
    model.freeze_bn()
    model.defomencoder.eval()

    trainable = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    optimizer = torch.optim.AdamW(
        trainable.values(), lr=args.lr, weight_decay=args.weight_decay, eps=1e-8
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=args.steps,
        pct_start=0.05,
        cycle_momentum=False,
        anneal_strategy="linear",
    )
    loader = make_loader(args)
    iterator = iter(loader)
    started = time.time()
    last_metrics = {}

    step = 0
    while step < args.steps:
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)

        images = batch["img"].cuda(non_blocking=True)
        image1 = images[:, :, 0].flatten(0, 1)
        image2 = images[:, :, 1].flatten(0, 1)
        disparity = batch["disp"][:, :, 0].flatten(0, 1).cuda(non_blocking=True)
        valid = batch["valid_disp"].flatten(0, 1).cuda(non_blocking=True)
        if not torch.any(valid >= 0.5):
            continue
        step += 1

        optimizer.zero_grad(set_to_none=True)
        predictions = model(
            image1,
            image2,
            iters=args.train_iters,
            scale_iters=args.scale_iters,
        )
        loss, metrics = sequence_loss(predictions, disparity, valid)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0)
        optimizer.step()
        scheduler.step()
        last_metrics = {"loss": float(loss), **metrics}
        if step == 1 or step % 10 == 0:
            print(json.dumps({
                "step": step,
                "lr": optimizer.param_groups[0]["lr"],
                **last_metrics,
            }), flush=True)

    trainable_names = set(trainable)
    adapter = {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
        if name in trainable_names
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "adapter": adapter,
        "base_checkpoint": str(args.checkpoint),
        "steps": args.steps,
        "lr": args.lr,
        "seed": args.seed,
    }, args.output)
    print(json.dumps({
        "output": str(args.output),
        "elapsed_seconds": time.time() - started,
        "trainable_parameters": sum(parameter.numel() for parameter in trainable.values()),
        "adapter_tensors": len(adapter),
        **last_metrics,
    }), flush=True)


if __name__ == "__main__":
    main()
