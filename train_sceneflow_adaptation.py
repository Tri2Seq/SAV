"""Continue StereoAnyVideo training on original or distribution-aligned SceneFlow."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stereoanyvideo.datasets.video_datasets import fetch_dataloader
from stereoanyvideo.models.core.stereoanyvideo import StereoAnyVideo
from stereoanyvideo.train_utils.losses import sequence_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--sceneflow_root", type=Path, required=True)
    parser.add_argument("--sceneflow_index", type=Path)
    parser.add_argument(
        "--train_datasets",
        nargs="+",
        default=["things", "monkaa", "driving"],
    )
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--sample_len", type=int, default=5)
    parser.add_argument("--crop_size", type=int, nargs=2, default=[256, 512])
    parser.add_argument("--spatial_scale", type=float, nargs=2, default=[-0.2, 0.4])
    parser.add_argument("--saturation_range", type=float, nargs=2, default=[0, 1.4])
    parser.add_argument("--train_iters", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mixed_precision", action="store_true")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_checkpoint(model: StereoAnyVideo, path: Path) -> None:
    state = torch.load(path, map_location="cpu")
    if "model" in state:
        state = state["model"]
    if "state_dict" in state:
        state = state["state_dict"]
    if next(iter(state)).startswith("module."):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)


def make_loader(args: argparse.Namespace):
    args.image_size = args.crop_size
    args.noyjitter = False
    args.img_gamma = None
    args.do_flip = False
    return fetch_dataloader(args)


def compute_loss(model, batch, train_iters):
    images = batch["img"].cuda(non_blocking=True)
    target = batch["disp"].cuda(non_blocking=True)
    valid = batch["valid_disp"].cuda(non_blocking=True)
    predictions = model(
        images[:, :, 0],
        images[:, :, 1],
        iters=train_iters,
        test_mode=False,
    )
    loss = predictions.new_zeros(())
    epes = []
    for frame_index in range(images.shape[1]):
        frame_loss, metrics = sequence_loss(
            predictions[:, frame_index],
            -target[:, frame_index, 0],
            valid[:, frame_index, 0],
        )
        loss = loss + frame_loss / images.shape[1]
        epes.append(metrics["epe"])
    return loss, float(np.mean(epes))


def save_checkpoint(model, optimizer, step, output_dir):
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "total_steps": step,
        },
        output_dir / f"model_{step:06d}.pth",
    )


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(
        json.dumps(vars(args), indent=2, default=str) + "\n"
    )

    loader = make_loader(args)
    model = StereoAnyVideo(mixed_precision=args.mixed_precision)
    load_checkpoint(model, args.checkpoint)
    for parameter in model.depthnet.depthanything.parameters():
        parameter.requires_grad_(False)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    model.cuda().train()
    model.freeze_bn()
    model.depthnet.depthanything.eval()

    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.lr,
        weight_decay=args.weight_decay,
        eps=1e-8,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=args.steps,
        pct_start=0.01,
        cycle_momentum=False,
        anneal_strategy="linear",
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.mixed_precision)
    print(
        json.dumps(
            {
                "clips": len(loader.dataset),
                "trainable_parameters": sum(p.numel() for p in parameters),
                "seed": args.seed,
            }
        ),
        flush=True,
    )

    seed_everything(args.seed)
    iterator = iter(loader)
    for step in range(1, args.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=args.mixed_precision):
            loss, epe = compute_loss(model, batch, args.train_iters)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        scaler.step(optimizer)
        scaler.update()
        if step < args.steps:
            scheduler.step()

        if step == 1 or step % 20 == 0:
            print(
                json.dumps(
                    {
                        "step": step,
                        "loss": float(loss.detach()),
                        "train_epe": epe,
                        "learning_rate": optimizer.param_groups[0]["lr"],
                    }
                ),
                flush=True,
            )
        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint(model, optimizer, step, args.output_dir)


if __name__ == "__main__":
    main()
