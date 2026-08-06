"""Short supervised AquaStereo adaptation on early SCARED training frames."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn.functional as F


SCARED_DISPARITY_SCALE = 128.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--aqua_root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--frames_per_keyframe", type=int, default=20)
    parser.add_argument("--train_iters", type=int, default=22)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def sequence_loss(agg_preds, iter_preds, disp_gt, valid, gamma=0.9):
    magnitude = disp_gt[:, 0].abs()
    mask0 = ((valid >= 0.5) & (magnitude < 192)).unsqueeze(1)
    mask1 = ((valid >= 0.5) & (magnitude < 384)).unsqueeze(1)
    mask2 = ((valid >= 0.5) & (magnitude < 700)).unsqueeze(1)
    loss = F.smooth_l1_loss(
        agg_preds[0][mask0], disp_gt[mask0], reduction="mean"
    )
    loss += 0.5 * F.smooth_l1_loss(
        agg_preds[1][mask1], disp_gt[mask1], reduction="mean"
    )
    loss += 0.2 * F.smooth_l1_loss(
        agg_preds[2][mask2], disp_gt[mask2], reduction="mean"
    )
    adjusted_gamma = gamma ** (15 / (len(iter_preds) - 1))
    for index, prediction in enumerate(iter_preds):
        weight = adjusted_gamma ** (len(iter_preds) - index - 1)
        loss += weight * (prediction - disp_gt).abs()[mask2].mean()
    epe = (iter_preds[-1] - disp_gt).abs()[mask2].mean()
    return loss, epe


def collect_pairs(data_root: Path, frames_per_keyframe: int):
    pairs = []
    for dataset_id in range(1, 6):
        dataset_dir = data_root / f"dataset_{dataset_id}"
        for keyframe_dir in sorted(dataset_dir.glob("keyframe_*")):
            data_dir = keyframe_dir / "data"
            left = sorted((data_dir / "left_rectified").glob("*.png"))
            right = sorted((data_dir / "right_rectified").glob("*.png"))
            disparity = sorted((data_dir / "disparity").glob("*.png"))
            count = min(len(left), len(right), len(disparity), frames_per_keyframe)
            pairs.extend(zip(left[:count], right[:count], disparity[:count]))
    return pairs


def load_augmented_pair(paths, augmentor):
    left_path, right_path, disparity_path = paths
    left = cv2.cvtColor(
        cv2.imread(str(left_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB
    )
    right = cv2.cvtColor(
        cv2.imread(str(right_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB
    )
    disparity = (
        cv2.imread(str(disparity_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
        / SCARED_DISPARITY_SCALE
    )
    flow = np.stack([disparity, np.zeros_like(disparity)], axis=-1)
    left, right, flow = augmentor(left, right, flow)
    disparity = flow[..., 0]
    valid = (disparity > 0) & np.isfinite(disparity)
    left = torch.from_numpy(left).permute(2, 0, 1).float().unsqueeze(0)
    right = torch.from_numpy(right).permute(2, 0, 1).float().unsqueeze(0)
    disparity = torch.from_numpy(disparity).unsqueeze(0).unsqueeze(0)
    valid = torch.from_numpy(valid).unsqueeze(0).float()
    return left.cuda(), right.cuda(), disparity.cuda(), valid.cuda()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    sys.path.insert(0, str(args.aqua_root))
    from core.AquaStereo import AquaStereo
    from core.utils.augmentor import FlowAugmentor

    config = SimpleNamespace(
        restore_ckpt=str(args.checkpoint),
        hidden_dims=[128, 128, 128],
        corr_levels=2,
        corr_radius=4,
        n_downsample=2,
        n_gru_layers=3,
        max_disp=768,
        s_disp_range=48,
        m_disp_range=96,
        l_disp_range=192,
        s_disp_interval=1,
        m_disp_interval=2,
        l_disp_interval=4,
        num_perception_frame=2,
        vit_size="vitb",
        mixed_precision=True,
        precision_dtype="bfloat16",
    )
    model = AquaStereo(config).cuda()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    state = checkpoint.get("model_state", checkpoint)
    model.load_state_dict(state, strict=True)

    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)
    model.train()
    model.encoder.eval()
    model.freeze_bn()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=args.learning_rate, weight_decay=1e-5
    )

    pairs = collect_pairs(args.data_root, args.frames_per_keyframe)
    if not pairs:
        raise RuntimeError("No SCARED dataset_1..5 pairs found")
    augmentor = FlowAugmentor(
        crop_size=(512, 640),
        min_scale=-0.4,
        max_scale=0.8,
        do_flip=False,
        yjitter=True,
        saturation_range=[0, 1.4],
    )
    order = random.Random(args.seed)
    print(
        f"pairs={len(pairs)} trainable={sum(p.numel() for p in trainable):,} "
        f"frozen_encoder={sum(p.numel() for p in model.encoder.parameters()):,}",
        flush=True,
    )

    for step in range(1, args.steps + 1):
        left, right, target, valid = load_augmented_pair(
            pairs[order.randrange(len(pairs))], augmentor
        )
        optimizer.zero_grad(set_to_none=True)
        agg_preds, iter_preds = model(
            left, right, iters=args.train_iters, test_mode=False
        )
        loss, epe = sequence_loss(
            agg_preds, iter_preds, target, valid
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        if step == 1 or step % 10 == 0:
            print(
                f"step={step:04d} loss={loss.item():.4f} "
                f"epe={epe.item():.4f} "
                f"memory_gib={torch.cuda.max_memory_allocated() / 2**30:.2f}",
                flush=True,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": {
                name: value.detach().cpu()
                for name, value in model.state_dict().items()
            },
            "step": args.steps,
            "vit_size": "vitb",
        },
        args.output,
    )
    print(f"saved={args.output}", flush=True)


if __name__ == "__main__":
    main()
