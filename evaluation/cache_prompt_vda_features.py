"""Cache frozen VDA features paired with PromptStereo disparities."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from probe_apct_candidate_recall import load_checkpoint
from stereoanyvideo.models.core.stereoanyvideo import StereoAnyVideo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--prediction_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--clips", required=True)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def clip_dir(data_root: Path, clip: str) -> Path:
    match = re.fullmatch(r"d(\d+)k(\d+)", clip)
    if match is None:
        raise ValueError(f"Invalid clip: {clip}")
    dataset, keyframe = match.groups()
    return data_root / f"dataset_{dataset}" / f"keyframe_{keyframe}"


def output_name(clip: str) -> str:
    dataset, keyframe = re.fullmatch(r"d(\d+)k(\d+)", clip).groups()
    return f"d{dataset}_k{keyframe}"


def load_video(paths: list[Path], height: int) -> torch.Tensor:
    frames = []
    for path in paths:
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        width = round(image.shape[1] * height / image.shape[0])
        image = cv2.resize(
            image, (width, height), interpolation=cv2.INTER_LINEAR
        )
        frames.append(
            torch.from_numpy(np.ascontiguousarray(image))
            .permute(2, 0, 1)
            .float()
        )
    return torch.stack(frames).cuda()


@torch.inference_mode()
def cache_clip(
    model: StereoAnyVideo,
    args: argparse.Namespace,
    clip: str,
) -> None:
    source = clip_dir(args.data_root, clip)
    paths = sorted((source / "data/left_rectified").glob("*.png"))[
        : args.max_frames
    ]
    video = load_video(paths, args.input_height) / 255.0
    mean = video.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    std = video.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    feature = model.depthnet(((video - mean) / std)[None])[0].float().cpu()

    output = args.output_root / output_name(clip)
    output.mkdir(parents=True, exist_ok=True)
    for index, frame_feature in enumerate(feature):
        np.save(
            output / f"vda_feature_{index:05d}.npy",
            frame_feature.numpy().astype(np.float16),
        )
        disparity = np.load(
            args.prediction_root / clip / f"disparity_{index:05d}.npy"
        ).astype(np.float32)
        np.save(output / f"disparity_{index:05d}.npy", disparity)
    print(f"{clip} cached {len(feature)} frames", flush=True)


def main() -> None:
    args = parse_args()
    model = StereoAnyVideo(mixed_precision=False)
    load_checkpoint(model, args.checkpoint)
    model.cuda().eval()
    for clip in args.clips.split(","):
        cache_clip(model, args, clip)


if __name__ == "__main__":
    main()
