"""Adapt only SAV's framewise matching front-end on static Middlebury pairs."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stereoanyvideo.datasets.frame_utils import readDispMiddlebury
from stereoanyvideo.models.core.stereoanyvideo import StereoAnyVideo
from stereoanyvideo.train_scared_adaptation import (
    load_checkpoint,
    seed_everything,
)
from stereoanyvideo.train_utils.losses import sequence_loss


class MiddleburySpatialDataset(Dataset):
    def __init__(
        self,
        root: Path,
        crop_size: tuple[int, int],
        samples_per_epoch: int,
    ):
        self.scenes = sorted(root.glob("*/disp0GT.pfm"))
        if not self.scenes:
            raise RuntimeError(f"No Middlebury training scenes found in {root}")
        self.crop_height, self.crop_width = crop_size
        self.samples_per_epoch = samples_per_epoch

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        disparity_path = self.scenes[index % len(self.scenes)]
        scene = disparity_path.parent
        left = np.asarray(Image.open(scene / "im0.png").convert("RGB"))
        right = np.asarray(Image.open(scene / "im1.png").convert("RGB"))
        disparity, valid = readDispMiddlebury(str(disparity_path))
        height, width = disparity.shape
        if height < self.crop_height or width < self.crop_width:
            raise RuntimeError(
                f"{scene.name} is smaller than the requested crop "
                f"{self.crop_height}x{self.crop_width}"
            )
        top = random.randrange(height - self.crop_height + 1)
        left_edge = random.randrange(width - self.crop_width + 1)
        region = (
            slice(top, top + self.crop_height),
            slice(left_edge, left_edge + self.crop_width),
        )
        images = np.stack((left[region], right[region]))
        images = torch.from_numpy(images.copy()).permute(0, 3, 1, 2).float()
        target = torch.from_numpy(disparity[region].copy()).float()[None]
        mask = torch.from_numpy(valid[region].copy()).bool()
        return {"images": images, "disparity": target, "valid": mask}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--middlebury_root", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--crop_size", type=int, nargs=2, default=[256, 320])
    parser.add_argument("--train_iters", type=int, default=6)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mixed_precision", action="store_true")
    return parser.parse_args()


def select_spatial_parameters(model: StereoAnyVideo) -> list[torch.Tensor]:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for module in (model.fnet, model.depthnet.conv, model.corr_mlp):
        for parameter in module.parameters():
            parameter.requires_grad_(True)
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def save_checkpoint(
    model: StereoAnyVideo,
    optimizer: torch.optim.Optimizer,
    step: int,
    output_dir: Path,
) -> None:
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
    dataset = MiddleburySpatialDataset(
        args.middlebury_root,
        tuple(args.crop_size),
        samples_per_epoch=args.steps,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        generator=torch.Generator().manual_seed(args.seed),
    )

    model = StereoAnyVideo(mixed_precision=args.mixed_precision)
    load_checkpoint(model, args.checkpoint)
    parameters = select_spatial_parameters(model)
    model.cuda().train()
    model.freeze_bn()
    model.depthnet.depthanything.eval()
    model.cnet.eval()
    model.update_block.eval()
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
                "scenes": len(dataset.scenes),
                "trainable_parameters": sum(p.numel() for p in parameters),
                "seed": args.seed,
            }
        ),
        flush=True,
    )

    for step, batch in enumerate(loader, start=1):
        images = batch["images"].cuda(non_blocking=True)[:, None]
        target = batch["disparity"].cuda(non_blocking=True)
        valid = batch["valid"].cuda(non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=args.mixed_precision):
            predictions = model(
                images[:, :, 0],
                images[:, :, 1],
                iters=args.train_iters,
                test_mode=False,
            )
            loss, metrics = sequence_loss(
                predictions[:, 0],
                target,
                valid,
            )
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
                        "train_epe": metrics["epe"],
                        "learning_rate": optimizer.param_groups[0]["lr"],
                    }
                ),
                flush=True,
            )
        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint(model, optimizer, step, args.output_dir)


if __name__ == "__main__":
    main()
