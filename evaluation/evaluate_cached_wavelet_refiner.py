"""Evaluate a WTRefine checkpoint from cached SAV predictions and features."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_root", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--datasets", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def metric(error: np.ndarray) -> dict[str, float]:
    return {
        "epe_px": float(error.mean()),
        "bad1_pct": float((error > 1).mean() * 100),
        "bad2_pct": float((error > 2).mean() * 100),
    }


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from models.core.wavelet_refinement import WTRefine

    model = WTRefine().cuda().eval()
    state = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(state.get("model", state))
    per_clip = {}

    with torch.inference_mode():
        for clip_dir in sorted(args.cache_root.iterdir()):
            if not clip_dir.is_dir():
                continue
            dataset, keyframe = clip_dir.name.split("_")
            dataset_id = int(dataset.removeprefix("d"))
            if dataset_id not in args.datasets:
                continue
            target_dir = (
                args.data_root
                / f"dataset_{dataset_id}"
                / f"keyframe_{keyframe.removeprefix('k')}"
                / "data/disparity"
            )
            base_errors, refined_errors = [], []
            for feature_path in sorted(clip_dir.glob("vda_feature_*.npy")):
                index = feature_path.stem.rsplit("_", 1)[-1]
                prediction = np.load(
                    clip_dir / f"disparity_{index}.npy"
                ).astype(np.float32)
                target = (
                    cv2.imread(
                        str(target_dir / f"{int(index):06d}.png"),
                        cv2.IMREAD_UNCHANGED,
                    ).astype(np.float32)
                    / 128.0
                )
                feature = torch.from_numpy(
                    np.load(feature_path).astype(np.float32)
                )[None].cuda()
                input_size = (feature.shape[-2] * 4, feature.shape[-1] * 4)
                native_to_input = input_size[1] / prediction.shape[-1]
                prediction_input = F.interpolate(
                    torch.from_numpy(prediction)[None, None].cuda(),
                    size=input_size,
                    mode="bilinear",
                    align_corners=False,
                )[:, 0] * native_to_input
                refined = model(feature, prediction_input)[:, None]
                refined = F.interpolate(
                    refined,
                    size=target.shape,
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].cpu().numpy() / native_to_input
                valid = target > 0
                base_errors.append(np.abs(prediction[valid] - target[valid]))
                refined_errors.append(np.abs(refined[valid] - target[valid]))
            per_clip[clip_dir.name] = {
                "baseline": metric(np.concatenate(base_errors)),
                "refined": metric(np.concatenate(refined_errors)),
            }

    macro = {}
    for variant in ("baseline", "refined"):
        macro[variant] = {
            name: float(np.mean([clip[variant][name] for clip in per_clip.values()]))
            for name in ("epe_px", "bad1_pct", "bad2_pct")
        }
    result = {
        "protocol": "WTRefine trained on d1-5; evaluated on d6-7",
        "checkpoint": str(args.checkpoint),
        "macro": macro,
        "per_clip": per_clip,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(macro, indent=2))


if __name__ == "__main__":
    main()
