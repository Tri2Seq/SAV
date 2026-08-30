#!/usr/bin/env python3
"""Train the independent S3L reproduction on the paper's SCARED split."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from datasets.scared_s3l import S3LScaredVideoDataset
from losses.s3l_self_supervised import S3LLossWeights, S3LSelfSupervisedLoss
from models.s3l import S3LDepthModel


def training_stage(epoch: int) -> int:
    return 1 if epoch < 20 else 2 if epoch < 30 else 3


def initialize_distributed() -> tuple[int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(os.environ.get("S3L_DDP_BACKEND", "nccl"))
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    return local_rank, world_size, device


def set_learning_rate(optimizer: torch.optim.Optimizer, initial: float, epoch: int, milestones: list[int]) -> None:
    factor = 0.5 ** sum(epoch >= milestone for milestone in milestones)
    for group in optimizer.param_groups:
        group["lr"] = initial * factor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/s3l_scared.yaml"))
    parser.add_argument("--manifest", type=Path, default=Path("splits/s3l_scared_local.json"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/s3l_reproduction"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-steps-per-epoch", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=0, help="Override the configured epoch count for smoke tests")
    parser.add_argument("--save-every", type=int, default=5)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    local_rank, world_size, device = initialize_distributed()
    is_main = local_rank == 0
    train_config = config["training"]
    random_seed = int(train_config.get("random_seed", 2026))
    random.seed(random_seed + local_rank)
    np.random.seed(random_seed + local_rank)
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)
    dataset = S3LScaredVideoDataset(
        args.manifest,
        "train",
        sequence_length=config["data"]["sequence_length"],
        stride=config["data"]["sequence_stride"],
        image_size=tuple(config["data"]["image_size"]),
    )
    sampler = (
        DistributedSampler(dataset, shuffle=True, seed=random_seed)
        if world_size > 1 else None
    )
    loader_generator = torch.Generator().manual_seed(random_seed + local_rank)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        generator=loader_generator,
    )
    model_config = config["model"]
    model = S3LDepthModel(
        feature_channels=tuple(model_config["feature_channels"]),
        hidden_channels=model_config["temporal_hidden_channels"],
        cost_groups=model_config["cost_groups"],
        disparity_min=model_config["disparity_min"],
        disparity_max=model_config["disparity_max"],
        disparity_levels=model_config["disparity_levels"],
    ).to(device)
    weights = S3LLossWeights(**train_config["loss_weights"])
    criterion = S3LSelfSupervisedLoss(
        weights,
        train_config["photometric_ssim_weight"],
        train_config["distillation_temperature"],
        train_config["half_object_edge_threshold"],
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_config["learning_rate"],
        betas=tuple(train_config["betas"]),
    )
    start_epoch = 1
    global_step = 0
    resume_stereo_teacher_state = None
    resume_temporal_teacher_state = None
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"]) + 1
        global_step = int(state.get("global_step", 0))
        resume_stereo_teacher_state = state.get("stereo_teacher_model")
        resume_temporal_teacher_state = state.get("temporal_teacher_model")
    if world_size > 1:
        model = DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=True)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    args.output.mkdir(parents=True, exist_ok=True)
    log_path = args.output / "training.jsonl"

    final_epoch = args.epochs or train_config["epochs"]
    stereo_teacher_model: S3LDepthModel | None = None
    temporal_teacher_model: S3LDepthModel | None = None
    for epoch in range(start_epoch, final_epoch + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        raw_model = model.module if isinstance(model, DistributedDataParallel) else model
        stage = training_stage(epoch)
        if stage >= 2 and stereo_teacher_model is None:
            stereo_teacher_model = copy.deepcopy(raw_model).to(device)
            if resume_stereo_teacher_state is not None:
                stereo_teacher_model.load_state_dict(resume_stereo_teacher_state)
            stereo_teacher_model.set_training_stage(1)
            stereo_teacher_model.eval()
            for parameter in stereo_teacher_model.parameters():
                parameter.requires_grad = False
        if stage == 3 and temporal_teacher_model is None:
            temporal_teacher_model = copy.deepcopy(raw_model).to(device)
            if resume_temporal_teacher_state is not None:
                temporal_teacher_model.load_state_dict(resume_temporal_teacher_state)
            temporal_teacher_model.set_training_stage(2)
            temporal_teacher_model.eval()
            for parameter in temporal_teacher_model.parameters():
                parameter.requires_grad = False
        raw_model.set_training_stage(stage)
        set_learning_rate(optimizer, train_config["learning_rate"], epoch, train_config["halve_learning_rate_at"])
        model.train()
        for step, batch in enumerate(loader, start=1):
            if args.max_steps_per_epoch and step > args.max_steps_per_epoch:
                break
            left = batch["left"].to(device, non_blocking=True)
            right = batch["right"].to(device, non_blocking=True)
            intrinsics = batch["intrinsics"].to(device, non_blocking=True)
            focal_baseline = batch["focal_baseline"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                stereo_teacher_output = None
                temporal_teacher_output = None
                if stereo_teacher_model is not None:
                    with torch.no_grad():
                        stereo_teacher_output = stereo_teacher_model(
                            left, right, intrinsics, focal_baseline
                        )
                if temporal_teacher_model is not None:
                    with torch.no_grad():
                        temporal_teacher_output = temporal_teacher_model(
                            left, right, intrinsics, focal_baseline
                        )
                output = model(left, right, intrinsics, focal_baseline)
                loss, terms = criterion(
                    output,
                    left,
                    right,
                    intrinsics,
                    epoch,
                    stereo_teacher=stereo_teacher_output,
                    temporal_teacher=temporal_teacher_output,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
            global_step += 1
            if is_main and (step == 1 or step % 50 == 0):
                record = {
                    "epoch": epoch,
                    "step": step,
                    "global_step": global_step,
                    "stage": training_stage(epoch),
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    **{key: float(value.detach()) for key, value in terms.items()},
                }
                with log_path.open("a") as handle:
                    handle.write(json.dumps(record) + "\n")
                print(record, flush=True)
        if is_main and (
            epoch % args.save_every == 0 or epoch in {19, 29} or epoch == final_epoch
        ):
            torch.save(
                {
                    "model": raw_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "global_step": global_step,
                    "config": config,
                    "stereo_teacher_model": (
                        None if stereo_teacher_model is None else stereo_teacher_model.state_dict()
                    ),
                    "temporal_teacher_model": (
                        None if temporal_teacher_model is None else temporal_teacher_model.state_dict()
                    ),
                },
                args.output / f"epoch_{epoch:02d}.pt",
            )
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
