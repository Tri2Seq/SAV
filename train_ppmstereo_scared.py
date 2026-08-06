"""Short supervised SCARED adaptation for the official PPMStereo model."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT.parent))

from stereoanyvideo.datasets.endo_datasets import SCAREDDataset, _EndoSequenceBase


class ManifestSCAREDClips(SCAREDDataset):
    def __init__(
        self,
        root: Path,
        frame_counts: Path,
        aug_params: dict,
        sample_len: int,
    ):
        _EndoSequenceBase.__init__(self, aug_params)
        self.root = root
        self.split = "train"
        for key, count in json.loads(frame_counts.read_text()).items():
            dataset_id, keyframe_id = map(int, key.split("_"))
            data = (
                root
                / f"dataset_{dataset_id}"
                / f"keyframe_{keyframe_id}"
                / "data"
            )
            for start in range(0, count - sample_len + 1, sample_len):
                indices = range(start, start + sample_len)
                self.samples.append(
                    {
                        "left": [
                            str(data / "left_rectified" / f"{index:06d}.png")
                            for index in indices
                        ],
                        "right": [
                            str(data / "right_rectified" / f"{index:06d}.png")
                            for index in indices
                        ],
                        "disp": [
                            str(data / "disparity" / f"{index:06d}.png")
                            for index in indices
                        ],
                        "name": f"dataset_{dataset_id}_keyframe_{keyframe_id}",
                        "scale": 1.0,
                        "hw": (1024, 1280),
                    }
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ppmstereo_root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument(
        "--trainable",
        choices=("head", "update", "temporal"),
        default="head",
    )
    parser.add_argument("--train_iters", type=int, default=10)
    parser.add_argument("--max_flow", type=float, default=256.0)
    parser.add_argument("--sample_len", type=int, default=5)
    parser.add_argument("--crop_size", type=int, nargs=2, default=(512, 640))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--dataset_ids", type=int, nargs="+", default=(1, 2, 3, 4, 5)
    )
    parser.add_argument("--frame_counts", type=Path)
    parser.add_argument(
        "--data_root",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared_processed"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    aug_params = {
        "crop_size": args.crop_size,
        "min_scale": -0.2,
        "max_scale": 0.4,
        "do_flip": False,
        "yjitter": True,
        "saturation_range": [0, 1.4],
    }
    if args.frame_counts:
        dataset = ManifestSCAREDClips(
            root=args.data_root,
            frame_counts=args.frame_counts,
            aug_params=aug_params,
            sample_len=args.sample_len,
        )
    else:
        dataset = SCAREDDataset(
            root=args.data_root,
            split="train",
            dataset_ids=args.dataset_ids,
            aug_params=aug_params,
            sample_len=args.sample_len,
            clip_hop=args.sample_len,
        )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        generator=torch.Generator().manual_seed(args.seed),
    )

    sys.path.insert(0, str(args.ppmstereo_root))
    from models.core.ppmstereo import PPMStereo
    from train_utils.losses import sequence_loss

    model = PPMStereo(
        max_disp=256,
        mixed_precision=True,
        num_frames=args.sample_len,
        attention_type="self_stereo_temporal_update_time_update_space",
        use_3d_update_block=True,
        different_update_blocks=True,
        use_convex_3d=True,
    )
    state = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )["model"]
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)

    model.time_embed.requires_grad_(True)
    model.att.requires_grad_(True)
    for block in (model.update_block04, model.update_block08, model.update_block16):
        block.uncertainty.requires_grad_(True)
        block.aggregator.requires_grad_(True)
    for module in (
        model.update_block04.gru,
        model.update_block04.flow_head,
        model.update_block04.mask_3d,
    ):
        module.requires_grad_(True)
    if args.trainable == "update":
        for block in (
            model.update_block04,
            model.update_block08,
            model.update_block16,
        ):
            block.requires_grad_(True)
    elif args.trainable == "temporal":
        for module in (
            model.time_attn_blocks,
            model.self_attn_blocks,
            model.cross_attn_blocks,
        ):
            module.requires_grad_(True)

    parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    trainable_names = [
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    trainable_count = sum(parameter.numel() for parameter in parameters)
    print(
        json.dumps(
            {
                "trainable_parameters": trainable_count,
                "total_parameters": sum(p.numel() for p in model.parameters()),
                "trainable": args.trainable,
            }
        ),
        flush=True,
    )

    model = model.cuda().train()
    model.freeze_bn()
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda")
    iterator = iter(loader)

    for step in range(1, args.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        images = batch["img"].cuda(non_blocking=True)
        target_disparity = batch["disp"][:, :, 0].cuda(non_blocking=True)
        target = -target_disparity
        valid = batch["valid_disp"][:, :, 0].unsqueeze(2).cuda(non_blocking=True)
        loss_valid = (valid >= 0.5) & (target_disparity < args.max_flow)
        if not loss_valid.any():
            continue

        model.train()
        model.freeze_bn()
        optimizer.zero_grad(set_to_none=True)
        predictions, uncertainties = model(
            images[:, :, 0],
            images[:, :, 1],
            iters=args.train_iters,
            test_mode=False,
        )
        loss, _ = sequence_loss(
            predictions,
            target,
            valid,
            uncertainties=uncertainties,
            max_flow=args.max_flow,
        )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(parameters, 0.99)
        scaler.step(optimizer)
        scaler.update()

        if step == 1 or step % 10 == 0:
            mask = loss_valid
            error = (predictions[-1].abs() - target_disparity).abs()
            print(
                json.dumps(
                    {
                        "step": step,
                        "loss": float(loss),
                        "epe": float(error[mask].mean()),
                        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                    }
                ),
                flush=True,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "steps": args.steps,
            "lr": args.lr,
            "seed": args.seed,
            "trainable": args.trainable,
            "trainable_parameters": trainable_count,
            "trainable_names": trainable_names,
        },
        args.output,
    )


if __name__ == "__main__":
    main()
