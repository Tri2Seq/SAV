"""Supervised SCARED adaptation for the official MoCha-Stereo model."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


REPO_ROOT = Path(__file__).resolve().parent
MOCHA_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/"
    "MoCha-Stereo/MoCha-Stereo"
)
sys.path.insert(0, str(REPO_ROOT.parent))

from stereoanyvideo.datasets.endo_datasets import SCAREDDataset, SCARED_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument(
        "--mode", choices=("full", "stereo", "initial"), default="full"
    )
    parser.add_argument("--train_iters", type=int, default=12)
    parser.add_argument("--sample_len", type=int, default=1)
    parser.add_argument("--crop_size", type=int, nargs=2, default=(256, 512))
    parser.add_argument("--train_scale", type=float, default=1.0)
    parser.add_argument("--high_disp_threshold", type=float, default=96.0)
    parser.add_argument("--high_disp_weight", type=float, default=1.0)
    parser.add_argument("--max_disparity_shift", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data_root", type=Path, default=Path(SCARED_ROOT))
    return parser.parse_args()


def model_args() -> SimpleNamespace:
    return SimpleNamespace(
        hidden_dims=[128, 128, 128],
        corr_implementation="reg",
        shared_backbone=False,
        corr_levels=2,
        corr_radius=4,
        n_downsample=2,
        slow_fast_gru=False,
        n_gru_layers=3,
        max_disp=192,
        mixed_precision=False,
    )


def sequence_loss(
    predictions: list[torch.Tensor],
    initial: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    gamma: float = 0.9,
    high_disp_threshold: float = 96.0,
    high_disp_weight: float = 1.0,
) -> torch.Tensor:
    valid = (valid >= 0.5) & (target < 192)
    pixel_weight = torch.where(
        target >= high_disp_threshold,
        target.new_tensor(high_disp_weight),
        target.new_tensor(1.0),
    )
    loss = (
        F.smooth_l1_loss(initial, target, reduction="none") * pixel_weight
    )[valid].sum() / pixel_weight[valid].sum()
    adjusted_gamma = gamma ** (15 / max(len(predictions) - 1, 1))
    for index, prediction in enumerate(predictions):
        weight = adjusted_gamma ** (len(predictions) - index - 1)
        error = (prediction - target).abs() * pixel_weight
        loss = loss + weight * error[valid].sum() / pixel_weight[valid].sum()
    return loss


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    scale_log2 = math.log2(args.train_scale)
    dataset = SCAREDDataset(
        aug_params={
            "crop_size": args.crop_size,
            "min_scale": scale_log2,
            "max_scale": scale_log2,
            "do_flip": False,
            "yjitter": False,
            "saturation_range": [0.8, 1.2],
            "gamma": [0.9, 1.1],
        },
        root=args.data_root,
        split="train",
        dataset_ids=[1, 2, 3, 4, 5],
        sample_len=args.sample_len,
        only_first_n_samples=-1,
    )
    dataset.augmentor.stretch_prob = 0.0
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        generator=torch.Generator().manual_seed(args.seed),
    )

    sys.path.insert(0, str(MOCHA_ROOT))
    sys.path.insert(0, str(MOCHA_ROOT / "core"))
    import timm

    create_model = timm.create_model

    def create_without_imagenet(*model_args, **model_kwargs):
        model_kwargs["pretrained"] = False
        model_kwargs.pop("pretrained_cfg", None)
        return create_model(*model_args, **model_kwargs)

    timm.create_model = create_without_imagenet
    from core.mocha_stereo import Mocha

    parallel_model = torch.nn.DataParallel(Mocha(model_args()))
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    parallel_model.load_state_dict(state, strict=True)
    model = parallel_model.module.cuda()
    if args.mode in ("stereo", "initial"):
        model.requires_grad_(False)
        modules = (model.mccv, model.cost_agg, model.classifier)
        if args.mode == "stereo":
            modules += (model.update_block, model.REMP)
        for module in modules:
            module.requires_grad_(True)
    parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-5)
    scaler = torch.cuda.amp.GradScaler()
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
        target = batch["disp"][:, :, 0].flatten(0, 1).cuda(non_blocking=True)
        valid = batch["valid_disp"].flatten(0, 1).cuda(non_blocking=True).bool()
        shift = random.randrange(0, args.max_disparity_shift + 1, 4)
        if shift:
            right = F.pad(
                right[..., shift:], (0, shift, 0, 0), mode="replicate"
            )
            target = target + shift
            x_coord = torch.arange(target.shape[-1], device=target.device)
            valid &= x_coord.view(1, 1, 1, -1) >= target

        model.train()
        model.freeze_bn()
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast():
            initial, predictions = model(
                left, right, iters=args.train_iters, test_mode=False
            )
            loss = sequence_loss(
                predictions,
                initial,
                target,
                valid,
                high_disp_threshold=args.high_disp_threshold,
                high_disp_weight=args.high_disp_weight,
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step == 1 or step % 10 == 0:
            error = (predictions[-1] - target).abs()
            mask = valid & (target < 192)
            print(
                json.dumps(
                    {
                        "step": step,
                        "loss": float(loss),
                        "epe": float(error[mask].mean()),
                        "peak_gib": (
                            torch.cuda.max_memory_allocated() / 2**30
                        ),
                    }
                ),
                flush=True,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model_state = model.state_dict()
    if args.mode == "initial":
        prefixes = ("mccv.", "cost_agg.", "classifier.")
        model_state = {
            name: value
            for name, value in model_state.items()
            if name.startswith(prefixes)
        }
    torch.save(
        {
            "model_state": model_state,
            "mode": args.mode,
            "steps": args.steps,
            "lr": args.lr,
            "high_disp_weight": args.high_disp_weight,
            "max_disparity_shift": args.max_disparity_shift,
            "seed": args.seed,
        },
        args.output,
    )


if __name__ == "__main__":
    main()
