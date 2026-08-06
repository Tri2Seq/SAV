"""Train one spatial reliability head for metric-grounded SLAM3R."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MetricGate(nn.Module):
    def __init__(self, initial_bias: float = -2.0) -> None:
        super().__init__()
        layers = [nn.Conv2d(8, 32, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(3):
            layers += [
                nn.Conv2d(32, 32, 3, padding=1),
                nn.ReLU(inplace=True),
            ]
        layers.append(nn.Conv2d(32, 1, 3, padding=1))
        self.net = nn.Sequential(*layers)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, initial_bias)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.net(features)
        return logits, torch.sigmoid(logits)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--prediction_root", type=Path, required=True)
    parser.add_argument("--candidate_root", type=Path, required=True)
    parser.add_argument("--video_candidate_root", type=Path, required=True)
    parser.add_argument("--slam3r_root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--crop_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def collect_records(root: Path) -> list[tuple[str, int, float]]:
    records = []
    for clip_dir in sorted(root.glob("d[123]k*")):
        calibration = json.loads(
            (clip_dir / "stereo_calib.json").read_text()
        )
        depth_to_disparity = -float(calibration["P2"]["data"][3])
        count = len(list((clip_dir / "data/disparity").glob("*.png")))
        records.extend(
            (clip_dir.name, index, depth_to_disparity)
            for index in range(min(count, 20))
        )
    return records


def feature_array(
    image: np.ndarray,
    base: np.ndarray,
    candidate: np.ndarray,
    video_candidate: np.ndarray,
    confidence_small: np.ndarray,
) -> np.ndarray:
    height, width = base.shape
    side = min(height, width)
    x0 = (width - side) // 2
    confidence = np.zeros_like(base, dtype=np.float32)
    log_confidence = np.log(np.maximum(confidence_small, 1.0))
    median = np.median(log_confidence)
    scale = np.median(np.abs(log_confidence - median)) + 1e-3
    confidence[:, x0 : x0 + side] = cv2.resize(
        ((log_confidence - median) / scale).astype(np.float32),
        (side, height),
        interpolation=cv2.INTER_LINEAR,
    )
    disparity_scale = np.median(base[:, x0 : x0 + side])
    residual = (candidate - base) / max(disparity_scale, 1e-3)
    video_residual = (
        (video_candidate - base) / max(disparity_scale, 1e-3)
    )
    return np.concatenate(
        [
            image.astype(np.float32).transpose(2, 0, 1) / 255.0,
            (base / disparity_scale)[None],
            np.clip(residual, -2.0, 2.0)[None],
            np.clip(np.abs(residual), 0.0, 2.0)[None],
            np.clip(video_residual, -2.0, 2.0)[None],
            np.clip(confidence, -5.0, 5.0)[None],
        ],
        axis=0,
    )


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    records = collect_records(args.data_root)
    model = MetricGate(initial_bias=2.0).cuda().train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-5
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=args.steps,
        pct_start=0.05,
        cycle_momentum=False,
    )
    confidence_cache = {}

    for step in range(1, args.steps + 1):
        clip, index, depth_to_disparity = records[
            rng.randrange(len(records))
        ]
        data_dir = args.data_root / clip / "data"
        image = cv2.cvtColor(
            cv2.imread(
                str(data_dir / "left_rectified" / f"{index:06d}.png")
            ),
            cv2.COLOR_BGR2RGB,
        )
        target = (
            cv2.imread(
                str(data_dir / "disparity" / f"{index:06d}.png"),
                cv2.IMREAD_UNCHANGED,
            ).astype(np.float32)
            / 128.0
        )
        base = np.load(
            args.prediction_root / clip / f"disparity_{index:05d}.npy"
        ).astype(np.float32)
        candidate = np.load(
            args.candidate_root / clip / f"disparity_{index:05d}.npy"
        ).astype(np.float32)
        video_candidate = np.load(
            args.video_candidate_root
            / clip
            / f"disparity_{index:05d}.npy"
        ).astype(np.float32)
        if clip not in confidence_cache:
            confidence_cache[clip] = np.load(
                args.slam3r_root / clip / "preds/registered_confs.npy"
            ).astype(np.float32)
        features = feature_array(
            image,
            base,
            candidate,
            video_candidate,
            confidence_cache[clip][index],
        )
        crop = args.crop_size
        x0 = (base.shape[1] - base.shape[0]) // 2
        x = rng.randrange(x0, x0 + base.shape[0] - crop + 1)
        y = rng.randrange(base.shape[0] - crop + 1)
        sl = np.s_[y : y + crop, x : x + crop]
        features_t = torch.from_numpy(features[:, sl[0], sl[1]])[None].cuda()
        base_t = torch.from_numpy(base[sl])[None, None].cuda()
        candidate_t = torch.from_numpy(candidate[sl])[None, None].cuda()
        target_t = torch.from_numpy(target[sl])[None, None].cuda()

        logits, gate = model(features_t)
        prediction = base_t + gate * (candidate_t - base_t)
        valid = (target_t > 0) & (prediction > 0)
        disparity_loss = (prediction - target_t).abs()[valid].mean()
        depth_loss = (
            depth_to_disparity / prediction.clamp_min(1e-3)
            - depth_to_disparity / target_t.clamp_min(1e-3)
        ).abs()[valid].mean()
        label = (
            (candidate_t - target_t).abs()
            < (base_t - target_t).abs()
        ).float()
        selection_loss = F.binary_cross_entropy_with_logits(
            logits[valid],
            label[valid],
            pos_weight=torch.tensor(5.0, device=logits.device),
        )
        loss = disparity_loss + 0.5 * depth_loss + 0.2 * selection_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 100 == 0:
            print(
                json.dumps(
                    {
                        "step": step,
                        "loss": float(loss.detach()),
                        "epe": float(disparity_loss.detach()),
                        "mae_mm": float(depth_loss.detach()),
                        "gate_mean": float(gate.mean().detach()),
                    }
                ),
                flush=True,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "config": {
                "steps": args.steps,
                "lr": args.lr,
                "crop_size": args.crop_size,
                "seed": args.seed,
                "records": len(records),
            },
        },
        args.output,
    )


if __name__ == "__main__":
    main()
