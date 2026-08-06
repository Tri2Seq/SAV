"""Apply the frozen SLAM3R metric reliability head."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from train_slam3r_metric_gate import MetricGate, feature_array


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--prediction_root", type=Path, required=True)
    parser.add_argument("--candidate_root", type=Path, required=True)
    parser.add_argument("--video_candidate_root", type=Path, required=True)
    parser.add_argument("--slam3r_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = MetricGate().cuda().eval()
    state = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True
    )["model"]
    model.load_state_dict(state)
    with torch.inference_mode():
        for clip in args.clips:
            output_dir = args.output_root / clip
            output_dir.mkdir(parents=True, exist_ok=True)
            confidence = np.load(
                args.slam3r_root / clip / "preds/registered_confs.npy"
            ).astype(np.float32)
            for index in range(min(args.max_frames, len(confidence))):
                image = cv2.cvtColor(
                    cv2.imread(
                        str(
                            args.data_root
                            / clip
                            / "data/left_rectified"
                            / f"{index:06d}.png"
                        )
                    ),
                    cv2.COLOR_BGR2RGB,
                )
                base = np.load(
                    args.prediction_root
                    / clip
                    / f"disparity_{index:05d}.npy"
                ).astype(np.float32)
                candidate = np.load(
                    args.candidate_root
                    / clip
                    / f"disparity_{index:05d}.npy"
                ).astype(np.float32)
                video_candidate = np.load(
                    args.video_candidate_root
                    / clip
                    / f"disparity_{index:05d}.npy"
                ).astype(np.float32)
                features = torch.from_numpy(
                    feature_array(
                        image,
                        base,
                        candidate,
                        video_candidate,
                        confidence[index],
                    )
                )[None].cuda()
                _, gate = model(features)
                prediction = (
                    torch.from_numpy(base)[None, None].cuda()
                    + gate
                    * torch.from_numpy(candidate - base)[None, None].cuda()
                )
                np.save(
                    output_dir / f"disparity_{index:05d}.npy",
                    prediction[0, 0].cpu().numpy().astype(np.float32),
                )


if __name__ == "__main__":
    main()
