"""Small, source-only SCARED adaptation pilots for PromptStereo."""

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
from accelerate import load_checkpoint_and_dispatch
from hydra.utils import instantiate
from omegaconf import OmegaConf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--prompt_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--depth_checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--trainable",
        choices=("refiner", "stereo", "full"),
        required=True,
    )
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--crop_size", type=int, nargs=2, default=(384, 768))
    parser.add_argument("--train_iters", type=int, default=8)
    parser.add_argument("--max_disp", type=int, default=576)
    parser.add_argument("--range_weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--dataset_ids", type=int, nargs="+", default=(1, 2, 3, 4, 5)
    )
    parser.add_argument("--frame_counts", type=Path)
    return parser.parse_args()


def collect_records(
    root: Path,
    dataset_ids: list[int],
    frame_counts: Path | None,
) -> list[tuple[Path, Path, Path]]:
    records = []
    if frame_counts:
        for key, count in json.loads(frame_counts.read_text()).items():
            dataset_id, keyframe_id = map(int, key.split("_"))
            if dataset_id not in dataset_ids:
                continue
            data = (
                root
                / f"dataset_{dataset_id}"
                / f"keyframe_{keyframe_id}"
                / "data"
            )
            records.extend(
                (
                    data / "left_rectified" / f"{index:06d}.png",
                    data / "right_rectified" / f"{index:06d}.png",
                    data / "disparity" / f"{index:06d}.png",
                )
                for index in range(count)
            )
    else:
        for dataset_id in dataset_ids:
            for clip in sorted(
                (root / f"dataset_{dataset_id}").glob("keyframe_*")
            ):
                left = sorted((clip / "data/left_rectified").glob("*.png"))
                right = sorted((clip / "data/right_rectified").glob("*.png"))
                target = sorted((clip / "data/disparity").glob("*.png"))
                records.extend(zip(left, right, target))
    if not records:
        raise RuntimeError(f"No training records under {root}")
    return records


def load_crop(
    record: tuple[Path, Path, Path],
    crop_size: tuple[int, int],
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    left = cv2.cvtColor(cv2.imread(str(record[0])), cv2.COLOR_BGR2RGB)
    right = cv2.cvtColor(cv2.imread(str(record[1])), cv2.COLOR_BGR2RGB)
    target = (
        cv2.imread(str(record[2]), cv2.IMREAD_UNCHANGED).astype(np.float32)
        / 128.0
    )
    crop_height, crop_width = crop_size
    height, width = target.shape
    y = rng.randrange(height - crop_height + 1)
    x = rng.randrange(width - crop_width + 1)
    left = left[y : y + crop_height, x : x + crop_width]
    right = right[y : y + crop_height, x : x + crop_width]
    target = target[y : y + crop_height, x : x + crop_width]
    return (
        torch.from_numpy(np.ascontiguousarray(left)).permute(2, 0, 1).float(),
        torch.from_numpy(np.ascontiguousarray(right)).permute(2, 0, 1).float(),
        torch.from_numpy(np.ascontiguousarray(target))[None],
    )


def set_trainable(model: torch.nn.Module, mode: str) -> list[str]:
    prefixes = {
        "refiner": ("update_block.", "conf.", "hnet.", "cnet."),
        "stereo": (
            "update_block.",
            "conf.",
            "hnet.",
            "cnet.",
            "hourglass.",
            "classifier.",
            "stem.",
            "spx_",
            "spx.",
            "desc.",
        ),
        "full": ("",),
    }[mode]
    names = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(prefixes))
        if parameter.requires_grad:
            names.append(name)
    return names


def sequence_loss(
    init_disp: torch.Tensor,
    predictions: list[torch.Tensor],
    target: torch.Tensor,
    max_disp: float,
    range_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    valid = (target > 0) & (target < max_disp)
    weight = 1.0 + range_weight * (target / 192.0).clamp(max=2.0)
    loss = (
        F.smooth_l1_loss(init_disp[valid], target[valid], reduction="none")
        * weight[valid]
    ).mean()
    gamma = 0.9 ** (15 / max(len(predictions) - 1, 1))
    for index, prediction in enumerate(predictions):
        prediction_weight = gamma ** (len(predictions) - index - 1)
        loss += prediction_weight * (
            (prediction - target).abs()[valid] * weight[valid]
        ).mean()
    epe = (predictions[-1] - target).abs()[valid].mean()
    return loss, epe


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    sys.path.insert(0, str(args.prompt_root))

    config = OmegaConf.load(args.prompt_root / "config/model/promptstereo.yaml")
    config.instance.cfg.gwc_max_disp = args.max_disp
    config.instance.cfg.pretrained_model.checkpoint = str(args.depth_checkpoint)
    model = instantiate(config.instance)
    model = load_checkpoint_and_dispatch(
        model, str(args.checkpoint), strict=True
    ).cuda()
    trainable_names = set_trainable(model, args.trainable)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=args.steps,
        pct_start=0.05,
        cycle_momentum=False,
    )
    records = collect_records(
        args.data_root,
        args.dataset_ids,
        args.frame_counts,
    )
    model.train()
    model.freeze_bn()

    for step in range(1, args.steps + 1):
        left, right, target = load_crop(
            records[rng.randrange(len(records))],
            tuple(args.crop_size),
            rng,
        )
        left = left[None].cuda()
        right = right[None].cuda()
        target = target[None].cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            init_disp, predictions = model(
                left, right, iters=args.train_iters
            )
            loss, epe = sequence_loss(
                init_disp,
                predictions,
                target,
                args.max_disp,
                args.range_weight,
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 10 == 0:
            print(
                json.dumps(
                    {
                        "step": step,
                        "loss": float(loss.detach()),
                        "epe": float(epe.detach()),
                        "lr": optimizer.param_groups[0]["lr"],
                    }
                ),
                flush=True,
            )

    state = model.state_dict()
    delta_state = {
        name: state[name].detach().cpu()
        for name in trainable_names
        if name in state
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": delta_state,
            "config": {
                "base_checkpoint": str(args.checkpoint),
                "trainable": args.trainable,
                "steps": args.steps,
                "lr": args.lr,
                "crop_size": args.crop_size,
                "train_iters": args.train_iters,
                "max_disp": args.max_disp,
                "range_weight": args.range_weight,
                "seed": args.seed,
                "dataset_ids": args.dataset_ids,
                "records": len(records),
            },
        },
        args.output,
    )


if __name__ == "__main__":
    main()
