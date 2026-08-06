"""Supervised SCARED fine-tuning for the official Endo-IGEV model."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stereoanyvideo.datasets.endo_datasets import SCAREDDataset, SCARED_ROOT
from stereoanyvideo.models.core.endo_igev_video import _load_igev


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--train_iters", type=int, default=6)
    parser.add_argument("--mode", choices=("full", "update"), default="full")
    parser.add_argument("--sample_len", type=int, default=2)
    parser.add_argument("--crop_size", type=int, nargs=2, default=(224, 448))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data_root", type=Path, default=Path(SCARED_ROOT))
    parser.add_argument(
        "--openstereo_root",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/OpenStereo"
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    dataset = SCAREDDataset(
        aug_params={
            "crop_size": args.crop_size,
            "min_scale": -0.1,
            "max_scale": 0.2,
            "do_flip": False,
            "yjitter": False,
            "saturation_range": [0.8, 1.2],
            "gamma": [0.9, 1.1],
        },
        root=args.data_root,
        split="train",
        dataset_ids=[1, 2, 3, 4, 5],
        sample_len=args.sample_len,
        only_first_n_samples=1,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    model = _load_igev(
        args.checkpoint, args.openstereo_root, args.train_iters
    ).cuda()
    if args.mode == "full":
        model.requires_grad_(True)
    else:
        model.update_block.requires_grad_(True)
        model.spx_2_gru.requires_grad_(True)
        model.spx_gru.requires_grad_(True)
    parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        parameters, lr=args.lr, weight_decay=1e-5
    )
    scaler = torch.amp.GradScaler("cuda")
    iterator = iter(loader)
    for step in range(1, args.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        images = batch["img"].cuda(non_blocking=True)
        left = images[:, :, 0].flatten(0, 1)
        right = images[:, :, 1].flatten(0, 1)
        target = batch["disp"].cuda(non_blocking=True)[:, :, 0, 0]
        target = target.flatten(0, 1)
        model.train()
        model.freeze_bn()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            output = model({"left": left, "right": right, "disp": target})
            loss, _ = model.get_loss(output, {"disp": target})
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        scaler.step(optimizer)
        scaler.update()
        valid = (target > 0) & (target < model.max_disp)
        error = (output["disp_pred"][:, 0] - target).abs()
        print(
            json.dumps(
                {
                    "step": step,
                    "loss": float(loss),
                    "epe": float(error[valid].mean()),
                    "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                }
            ),
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict()}, args.output)


if __name__ == "__main__":
    main()
