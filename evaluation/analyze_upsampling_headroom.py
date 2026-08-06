"""Measure whether SAV's final coarse disparity has useful refinement headroom."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


SCARED_DISPARITY_SCALE = 128.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--prediction_dir", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def metrics(error: np.ndarray) -> dict[str, float]:
    return {
        "epe_px": float(error.mean()),
        "bad1_pct": float((error > 1.0).mean() * 100.0),
        "bad2_pct": float((error > 2.0).mean() * 100.0),
    }


def convex_interval(coarse: np.ndarray, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    field = torch.from_numpy(coarse)[None, None]
    neighbors = F.unfold(field, kernel_size=3, padding=1).view(
        1, 9, coarse.shape[0], coarse.shape[1]
    )
    lower = F.interpolate(
        neighbors.min(dim=1, keepdim=True).values,
        size=(height, width),
        mode="nearest",
    )[0, 0]
    upper = F.interpolate(
        neighbors.max(dim=1, keepdim=True).values,
        size=(height, width),
        mode="nearest",
    )[0, 0]
    scale = width / coarse.shape[1]
    return (scale * lower).numpy(), (scale * upper).numpy()


def main() -> None:
    args = parse_args()
    data_dir = args.keyframe_dir / "data"
    gt_paths = sorted((data_dir / "disparity").glob("*.png"))
    pred_paths = sorted(args.prediction_dir.glob("disparity_*.npy"))
    coarse_paths = sorted(args.prediction_dir.glob("coarse_disparity_*.npy"))
    count = min(len(gt_paths), len(pred_paths), len(coarse_paths), args.max_frames)
    if count == 0:
        raise RuntimeError("No matching GT, prediction, and coarse disparity files")

    rows: dict[str, list[dict[str, float]]] = {
        "prediction": [],
        "convex_oracle": [],
        **{f"residual_oracle_r{r:g}": [] for r in (0.25, 0.5, 1.0, 2.0, 4.0)},
    }
    for gt_path, pred_path, coarse_path in zip(
        gt_paths[:count], pred_paths[:count], coarse_paths[:count]
    ):
        gt = (
            cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
            / SCARED_DISPARITY_SCALE
        )
        pred = np.load(pred_path).astype(np.float32).squeeze()
        old_width = pred.shape[1]
        if pred.shape != gt.shape:
            pred = cv2.resize(
                pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR
            )
            pred *= gt.shape[1] / old_width
        valid = (gt > 0) & np.isfinite(pred) & (pred > 0)
        base_error = np.abs(pred[valid] - gt[valid])
        rows["prediction"].append(metrics(base_error))

        coarse = np.load(coarse_path).astype(np.float32).squeeze()
        lower, upper = convex_interval(coarse, *gt.shape)
        projected = np.clip(gt, lower, upper)
        rows["convex_oracle"].append(metrics(np.abs(projected[valid] - gt[valid])))

        for radius in (0.25, 0.5, 1.0, 2.0, 4.0):
            oracle_error = np.maximum(base_error - radius, 0.0)
            rows[f"residual_oracle_r{radius:g}"].append(metrics(oracle_error))

    summary = {
        name: {
            key: float(np.mean([row[key] for row in method_rows]))
            for key in ("epe_px", "bad1_pct", "bad2_pct")
        }
        for name, method_rows in rows.items()
    }
    output = {
        "keyframe_dir": str(args.keyframe_dir),
        "prediction_dir": str(args.prediction_dir),
        "num_frames": count,
        "summary": summary,
        "per_frame": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output["summary"], indent=2))


if __name__ == "__main__":
    main()
