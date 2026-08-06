"""Fine-tune the official D-FUSE refinement head on SCARED datasets 1--7."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parent
DFUSE_ROOT = (
    ROOT.parent.parent / "external/D-FUSE"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--train_iters", type=int, default=6)
    parser.add_argument("--crop_size", type=int, nargs=2, default=[224, 448])
    parser.add_argument("--sample_len", type=int, default=5)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--split_file",
        type=Path,
        default=ROOT.parent / "EndoDAV/splits/scared_video/train_files.txt",
    )
    return parser.parse_args()


def sequence_keys(path: Path) -> set[tuple[int, int]]:
    keys = set()
    for line in path.read_text().splitlines():
        match = re.search(r"dataset(\d+)/keyframe(\d+)", line)
        if match:
            keys.add((int(match.group(1)), int(match.group(2))))
    return keys


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    sys.path.insert(0, str(ROOT.parent))
    sys.path.insert(0, str(DFUSE_ROOT / "Depth-Anything-V2"))
    sys.path.insert(0, str(DFUSE_ROOT))
    from stereoanyvideo.datasets.endo_datasets import SCAREDDataset
    from core.raft_stereo_depthbeta_refine import RAFTStereoDepthBetaRefine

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
        dataset_ids=list(range(1, 8)),
        sample_len=args.sample_len,
        only_first_n_samples=1,
        sequence_keys=sequence_keys(args.split_file),
    )
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        generator=torch.Generator().manual_seed(args.seed),
    )

    config = SimpleNamespace(
        depthany_model_dir=str(args.model_dir),
        hidden_dims=[128, 128, 128],
        corr_implementation="reg",
        shared_backbone=False,
        corr_levels=4,
        corr_radius=4,
        n_downsample=2,
        context_norm="batch",
        slow_fast_gru=False,
        n_gru_layers=3,
        lbp_neighbor_offsets=(
            "(-5,-5), (5,5), (5,-5), (-5,5), "
            "(-3,0), (3,0), (0,-3), (0,3)"
        ),
        modulation_ratio=1.0,
        modulation_alg="linear",
        conf_from_fea=True,
        refine_pool=False,
        refine_unet=False,
        mixed_precision=False,
        mixed_precision_dtype="float16",
    )
    parallel_model = torch.nn.DataParallel(RAFTStereoDepthBetaRefine(config))
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = {
        key: value
        for key, value in state.items()
        if "lbp_encoder.lbp_conv" not in key
    }
    parallel_model.load_state_dict(state, strict=False)
    model = parallel_model.module.cuda().eval()
    model.refinement.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-5)
    print(
        f"trainable_parameters={sum(p.numel() for p in parameters)} "
        f"clips={len(dataset)}",
        flush=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(
        json.dumps(vars(args), default=str, indent=2) + "\n"
    )
    iterator = iter(loader)
    for step in range(1, args.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        frame = (step - 1) % args.sample_len
        images = batch["img"][:, frame].cuda(non_blocking=True)
        target = -batch["disp"][:, frame, 0].cuda(non_blocking=True)
        valid = batch["valid_disp"][:, frame, 0].cuda(non_blocking=True).bool()

        output = model(
            images[:, 0],
            images[:, 1],
            iters=args.train_iters,
            test_mode=False,
        )
        predictions = output["disp_predictions"]
        mask = valid.unsqueeze(1) & (target.abs() < 700)
        loss = target.new_zeros(())
        for index, prediction in enumerate(predictions):
            weight = 0.9 ** (len(predictions) - index - 1)
            loss = loss + weight * (prediction - target).abs()[mask].mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        if step == 1 or step % 10 == 0:
            epe = (predictions[-1] - target).abs()[mask].mean()
            print(
                json.dumps(
                    {"step": step, "loss": float(loss), "epe": float(epe)}
                ),
                flush=True,
            )

    torch.save(
        model.refinement.state_dict(),
        args.output_dir / f"refinement_{args.steps:06d}.pth",
    )


if __name__ == "__main__":
    main()
