"""Conservatively adapt small LAS2 heads on source SCARED clips."""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from finetune_las2_h_scared import ScaredPairs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model_size", choices=("s", "l"), default="l")
    parser.add_argument(
        "--scope",
        choices=(
            "context",
            "fusion",
            "upsample",
            "refine",
            "decoder",
            "attention",
            "surface",
            "combined",
            "fnet_norm",
            "fnet_norm_refine",
            "fnet_fpn",
            "fnet_last",
            "cost_shallow",
            "cost",
            "all",
        ),
        required=True,
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument(
        "--loss_mode",
        choices=("clamped", "relative", "depth", "large", "specular"),
        default="clamped",
    )
    return parser.parse_args()


def adaptation_parameters(model: torch.nn.Module, scope: str):
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    if scope in ("fnet_norm", "fnet_norm_refine"):
        for module in model.fnet.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                for parameter in module.parameters():
                    parameter.requires_grad_(True)
        if scope == "fnet_norm_refine":
            for module in (
                model.refine_1,
                model.stem_2,
                model.refine_2,
                model.refine_3,
            ):
                for parameter in module.parameters():
                    parameter.requires_grad_(True)
        return [
            parameter for parameter in model.parameters()
            if parameter.requires_grad
        ]

    if scope == "fnet_fpn":
        selected = (
            model.fnet.fpn_layer4,
            model.fnet.fpn_layer3,
            model.fnet.fpn_layer2,
            model.fnet.out_conv,
        )
    elif scope == "fnet_last":
        selected = (
            model.fnet.backbone.stages_3,
            model.fnet.fpn_layer4,
        )
    elif scope == "cost_shallow":
        selected = (
            model.cost_agg.conv0,
            model.cost_agg.conv1,
            model.cost_agg.conv2,
            model.cost_agg.conv3,
            model.cost_agg.conv5,
            model.cost_agg.conv6,
            model.cost_agg.redir1,
            model.cost_agg.redir2,
            model.cost_agg.att0,
            model.cost_agg.att2,
            model.cost_agg.att4,
        )
    elif scope == "cost":
        selected = (model.cost_agg,)
    elif scope == "all":
        selected = (model,)
    else:
        selected = None

    modules = {
        "context": (model.refine_1,),
        "fusion": (model.stem_2, model.refine_2),
        "upsample": (model.refine_3,),
        "refine": (
            model.refine_1,
            model.stem_2,
            model.refine_2,
            model.refine_3,
        ),
        "decoder": (
            model.cost_agg.conv5,
            model.cost_agg.conv6,
            model.cost_agg.redir1,
            model.cost_agg.redir2,
        ),
        "attention": (
            model.cost_agg.att0,
            model.cost_agg.att2,
            model.cost_agg.att4,
        ),
    }
    if selected is None:
        if scope == "surface":
            selected = modules["refine"] + modules["attention"]
        elif scope == "combined":
            selected = sum(modules.values(), ())
        else:
            selected = modules[scope]
    for module in selected:
        for parameter in module.parameters():
            parameter.requires_grad_(True)
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def clamped_smooth_l1(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    mode: str,
    left: torch.Tensor,
) -> torch.Tensor:
    if mode == "depth":
        median = target[mask].median()
        error = F.smooth_l1_loss(
            median.square() / prediction.clamp_min(1e-3),
            median.square() / target.clamp_min(1e-3),
            reduction="none",
        )
        return error.clamp_max(5.0)[mask].mean()

    error = F.smooth_l1_loss(prediction, target, reduction="none").clamp_max(5.0)
    if mode == "clamped":
        return error[mask].mean()

    median = target[mask].median()
    if mode == "relative":
        weight = (median / target.clamp_min(1e-3)).clamp(0.25, 4.0)
    elif mode == "large":
        weight = (target / median).clamp(0.25, 4.0)
    else:
        weight = 1.0 + 2.0 * (left.amax(dim=1) > 240).to(error.dtype)
    weight = weight / weight[mask].mean()
    return (error * weight)[mask].mean()


def main() -> None:
    args = parse_args()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cuda.matmul.allow_tf32 = True

    sys.path.insert(0, str(args.source.resolve()))
    from core.models import build_model, load_model_weights

    device = torch.device(f"cuda:{args.gpu}")
    model = build_model(
        "las2",
        model_size=args.model_size,
        fnet_pretrained=False,
        max_disp=192,
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    load_model_weights(model, checkpoint, strict=True)
    model = model.to(device).eval()
    teacher = copy.deepcopy(model).requires_grad_(False).eval()
    parameters = adaptation_parameters(model, args.scope)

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
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=args.steps,
        pct_start=0.05,
    )
    iterator = iter(loader)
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
        with torch.no_grad(), torch.autocast(
            device_type="cuda", dtype=torch.bfloat16
        ):
            teacher_predictions = teacher(
                left, right, max_disp=192, test_mode=False
            )
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            predictions = model(left, right, max_disp=192, test_mode=False)
            supervised = []
            preservation = []
            for prediction, teacher_prediction in zip(
                predictions, teacher_predictions
            ):
                prediction = prediction[:, 0]
                if not prediction.requires_grad:
                    continue
                supervised.append(
                    clamped_smooth_l1(
                        prediction,
                        target,
                        valid,
                        args.loss_mode,
                        left,
                    )
                )
                preservation.append(
                    F.smooth_l1_loss(
                        prediction[~valid],
                        teacher_prediction[:, 0][~valid],
                    )
                )
            supervised_loss = torch.stack(supervised).mean()
            preservation_loss = torch.stack(preservation).mean()
            loss = supervised_loss + 0.2 * preservation_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 25 == 0:
            print(
                f"step={step} loss={loss.item():.6f} "
                f"supervised={supervised_loss.item():.6f} "
                f"preserve={preservation_loss.item():.6f}",
                flush=True,
            )

    protocol = {
        "dataset": "SCARED source clips",
        "clips": args.clips,
        "samples": len(dataset),
        "steps": args.steps,
        "seed": 0,
        "learning_rate": args.lr,
        "model_size": args.model_size,
        "trainable_parameters": sum(p.numel() for p in parameters),
        "train_scope": args.scope,
        "loss": "clamped smooth-L1 (tau=5) + 0.2 frozen-teacher preservation",
        "loss_mode": args.loss_mode,
        "input_resolution": [512, 640],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "protocol": protocol}, args.output)
    args.output.with_suffix(".json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    main()
