"""Short supervised pilot for EndoDAV-conditioned Endo-IGEV."""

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
from stereoanyvideo.models.core.endo_igev_video import EndoIGEVVideo


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--igev_checkpoint", type=Path, required=True)
    parser.add_argument("--endodav_checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--injection", choices=("hidden", "context"), required=True)
    parser.add_argument(
        "--temporal_mode", choices=("raw", "residual"), default="raw"
    )
    parser.add_argument("--train_local_update", action="store_true")
    parser.add_argument("--disable_temporal_projection", action="store_true")
    parser.add_argument("--local_lr", type=float, default=5e-6)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--train_iters", type=int, default=6)
    parser.add_argument("--sample_len", type=int, default=5)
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
    parser.add_argument(
        "--endodav_root",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/EndoDAV"
        ),
    )
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    seed_everything(args.seed)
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
    model = EndoIGEVVideo(
        args.igev_checkpoint,
        args.endodav_checkpoint,
        args.openstereo_root,
        args.endodav_root,
        injection=args.injection,
        temporal_mode=args.temporal_mode,
        train_iters=args.train_iters,
    ).cuda().train()
    local_parameters = []
    if args.train_local_update:
        for module in (
            model.igev.update_block.gru04,
            model.igev.update_block.disp_head,
            model.igev.update_block.mask_feat_4,
        ):
            module.requires_grad_(True)
            local_parameters.extend(module.parameters())
    parameter_groups = []
    if not args.disable_temporal_projection:
        parameter_groups.append(
            {
                "params": model.temporal_projection.parameters(),
                "lr": args.lr,
            }
        )
    if local_parameters:
        parameter_groups.append(
            {"params": local_parameters, "lr": args.local_lr}
        )
    optimizer = torch.optim.AdamW(
        parameter_groups,
        lr=args.lr,
        weight_decay=1e-5,
    )
    iterator = iter(loader)
    for step in range(1, args.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        images = batch["img"].cuda(non_blocking=True)
        target = batch["disp"].cuda(non_blocking=True)[:, :, 0, 0]
        valid = batch["valid_disp"].cuda(non_blocking=True)[:, :, 0].bool()
        valid = valid & (target > 0) & (target < 384)
        optimizer.zero_grad(set_to_none=True)
        predictions = model(images[:, :, 0], images[:, :, 1])
        loss = target.new_zeros(())
        gamma = 0.9
        for index, prediction in enumerate(predictions):
            weight = gamma ** (len(predictions) - index - 1)
            error = (prediction[:, :, 0] - target).abs()
            loss = loss + weight * error[valid].mean()
        loss.backward()
        trainable = [
            parameter
            for group in parameter_groups
            for parameter in group["params"]
        ]
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        final_error = (predictions[-1][:, :, 0] - target).abs()
        print(
            json.dumps(
                {
                    "step": step,
                    "loss": float(loss),
                    "epe": float(final_error[valid].mean()),
                    "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                }
            ),
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "temporal_projection": model.temporal_projection.state_dict(),
            "local_update": {
                "gru04": model.igev.update_block.gru04.state_dict(),
                "disp_head": model.igev.update_block.disp_head.state_dict(),
                "mask_feat_4": model.igev.update_block.mask_feat_4.state_dict(),
            }
            if args.train_local_update
            else None,
            "injection": args.injection,
            "temporal_mode": args.temporal_mode,
            "train_iters": args.train_iters,
        },
        args.output,
    )


if __name__ == "__main__":
    main()
