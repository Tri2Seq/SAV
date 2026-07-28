"""Measure clean/counterfactual prediction discrepancy on held SCARED clips."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.optical_flow import (
    Raft_Small_Weights,
    raft_small,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from stereoanyvideo.models.core.material_radiance import (
    material_radiance_counterfactual,
)
from stereoanyvideo.models.core.stereoanyvideo import StereoAnyVideo
from stereoanyvideo.train_scared_adaptation import (
    estimate_motion_flow,
    load_checkpoint,
)


DISPARITY_SCALE = 128.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--flow_updates", type=int, default=6)
    return parser.parse_args()


def load_clip(
    keyframe_dir: Path,
    max_frames: int,
    input_height: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    data_dir = keyframe_dir / "data"
    left_paths = sorted((data_dir / "left_rectified").glob("*.png"))
    right_paths = sorted((data_dir / "right_rectified").glob("*.png"))
    disparity_paths = sorted((data_dir / "disparity").glob("*.png"))
    count = min(
        len(left_paths), len(right_paths), len(disparity_paths), max_frames
    )
    count -= count % 5
    if count == 0:
        raise RuntimeError(f"No complete five-frame windows in {keyframe_dir}")

    frames = []
    disparities = []
    for left_path, right_path, disparity_path in zip(
        left_paths[:count],
        right_paths[:count],
        disparity_paths[:count],
    ):
        pair = []
        for path in (left_path, right_path):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise IOError(f"Could not read {path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pair.append(
                torch.from_numpy(np.ascontiguousarray(image))
                .permute(2, 0, 1)
                .float()
            )
        frames.append(torch.stack(pair))
        disparity = cv2.imread(
            str(disparity_path), cv2.IMREAD_UNCHANGED
        ).astype(np.float32) / DISPARITY_SCALE
        disparities.append(torch.from_numpy(disparity))

    video = torch.stack(frames)
    disparity = torch.stack(disparities)
    native_height, native_width = disparity.shape[-2:]
    input_width = round(native_width * input_height / native_height)
    video = F.interpolate(
        video.flatten(0, 1),
        size=(input_height, input_width),
        mode="bilinear",
        align_corners=False,
    ).unflatten(0, (count, 2))
    disparity = F.interpolate(
        disparity[:, None],
        size=(input_height, input_width),
        mode="nearest",
    )[:, 0]
    disparity *= input_width / native_width
    valid = torch.isfinite(disparity) & (disparity > 0)
    return video.cuda(), disparity.cuda(), valid.cuda()


def predict(
    model: StereoAnyVideo,
    images: torch.Tensor,
    iters: int,
) -> torch.Tensor:
    return model(
        images[None, :, 0],
        images[None, :, 1],
        iters=iters,
        test_mode=True,
    )[:, 0, 0]


def main() -> None:
    args = parse_args()
    video, disparity, valid = load_clip(
        args.keyframe_dir, args.max_frames, args.input_height
    )
    model = StereoAnyVideo(mixed_precision=False)
    load_checkpoint(model, args.checkpoint)
    model.cuda().eval()
    model.freeze_bn()
    motion_model = raft_small(
        weights=Raft_Small_Weights.DEFAULT,
        progress=False,
    ).cuda().eval()

    all_discrepancies = []
    center_discrepancies = []
    window_rows = []
    with torch.inference_mode():
        for window_index, start in enumerate(range(0, len(video), 5)):
            images = video[start : start + 5]
            target = disparity[start : start + 5]
            mask = valid[start : start + 5]
            center = 2
            source = 1 if window_index % 2 == 0 else 3
            normalized_left = images[:, 0] / 255.0
            target_to_source = estimate_motion_flow(
                motion_model,
                normalized_left[center : center + 1],
                normalized_left[source : source + 1],
                args.flow_updates,
            )
            source_to_target = estimate_motion_flow(
                motion_model,
                normalized_left[source : source + 1],
                normalized_left[center : center + 1],
                args.flow_updates,
            )
            counterfactual_right, renderer = (
                material_radiance_counterfactual(
                    normalized_left[center : center + 1],
                    images[center : center + 1, 1] / 255.0,
                    normalized_left[source : source + 1],
                    images[source : source + 1, 1] / 255.0,
                    target[center : center + 1],
                    target[source : source + 1],
                    mask[center : center + 1],
                    mask[source : source + 1],
                    target_to_source,
                    source_to_target,
                )
            )
            counterfactual = images.clone()
            counterfactual[center, 1] = 255.0 * counterfactual_right[0]
            clean_prediction = predict(model, images, args.iters)
            counterfactual_prediction = predict(
                model, counterfactual, args.iters
            )
            discrepancy = (
                counterfactual_prediction - clean_prediction
            ).abs()
            all_values = discrepancy[mask]
            center_values = discrepancy[center][mask[center]]
            all_discrepancies.append(all_values)
            center_discrepancies.append(center_values)
            window_rows.append(
                {
                    "start": start,
                    "source_relative_index": source,
                    "all_valid_mean_abs_px": float(all_values.mean()),
                    "center_valid_mean_abs_px": float(
                        center_values.mean()
                    ),
                    "counterfactual_support_fraction": float(
                        renderer["left_support"].float().mean()
                    ),
                }
            )

    output = {
        "keyframe_dir": str(args.keyframe_dir),
        "checkpoint": str(args.checkpoint),
        "protocol": {
            "windows": len(window_rows),
            "frames_per_window": 5,
            "source": "alternating relative indices 1 and 3",
            "input_height": args.input_height,
            "iters": args.iters,
            "flow_updates": args.flow_updates,
        },
        "all_valid_mean_abs_px": float(
            torch.cat(all_discrepancies).mean()
        ),
        "center_valid_mean_abs_px": float(
            torch.cat(center_discrepancies).mean()
        ),
        "windows": window_rows,
    }
    rendered = json.dumps(output, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
