"""Cache official online CoTracker3 tracks for SCARED clips."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--cotracker_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--grid_size", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.cotracker_root))
    from cotracker.models.core.model_utils import get_points_on_a_grid
    from cotracker.predictor import CoTrackerOnlinePredictor

    model = CoTrackerOnlinePredictor(
        checkpoint=str(args.checkpoint)
    ).cuda().eval()
    for clip in args.clips:
        paths = sorted(
            (args.data_root / clip / "data/left_rectified").glob("*.png")
        )[: args.max_frames]
        frames = [
            cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            for path in paths
        ]
        video = (
            torch.from_numpy(np.stack(frames))
            .permute(0, 3, 1, 2)[None]
            .float()
            .cuda()
        )
        start = time.perf_counter()
        model(
            video[:, : model.step],
            is_first_step=True,
            grid_size=args.grid_size,
        )
        tracks = visibility = None
        for index in range(0, len(frames) - model.step, model.step):
            tracks, visibility = model(
                video[:, index : index + 2 * model.step]
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        height, width = frames[0].shape[:2]
        queries = get_points_on_a_grid(
            args.grid_size,
            model.interp_shape,
            device=video.device,
        )[0]
        queries *= queries.new_tensor(
            [
                (width - 1) / (model.interp_shape[1] - 1),
                (height - 1) / (model.interp_shape[0] - 1),
            ]
        )
        tracks = tracks[0, : len(frames)].cpu().numpy().astype(np.float32)
        tracks[0] = queries.cpu().numpy()
        visibility = (
            visibility[0, : len(frames)].cpu().numpy().astype(np.uint8)
        )
        output_dir = args.output_root / clip
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_dir / "tracks.npz",
            tracks=tracks,
            visibility=visibility,
            queries=queries.cpu().numpy().astype(np.float32),
            grid_size=np.int32(args.grid_size),
        )
        print(
            f"{clip} tracks={tracks.shape[1]} "
            f"visible={visibility.mean():.4f} "
            f"fps={len(frames) / elapsed:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
