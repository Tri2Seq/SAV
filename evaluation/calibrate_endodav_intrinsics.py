"""Fit a four-scalar RGB intrinsics-head correction on SCARED datasets1--5."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from estimate_endodav_rgb_poses import load_rgb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--endodav_root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames_per_clip", type=int, default=2)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=320)
    return parser.parse_args()


def target_intrinsics(keyframe: Path, width: int, height: int) -> np.ndarray:
    calibration = json.loads((keyframe / "stereo_calib.json").read_text())
    projection = np.asarray(calibration["P1"]["data"], dtype=np.float64).reshape(3, 4)
    image = cv2.imread(
        str(sorted((keyframe / "data/left_rectified").glob("*.png"))[0]),
        cv2.IMREAD_COLOR,
    )
    target = projection[:3, :3].copy()
    target[0] *= width / image.shape[1]
    target[1] *= height / image.shape[0]
    return target


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.endodav_root))
    import models.decoders as decoders
    import models.encoders as encoders

    encoder = encoders.ResnetEncoder(18, False, 2)
    decoder = decoders.PoseDecoder(encoder.num_ch_enc, 1, 2)
    head = decoders.IntrinsicsHead(encoder.num_ch_enc)
    encoder.load_state_dict(torch.load(
        args.weights / "pose_encoder.pth", map_location="cpu", weights_only=False
    ))
    head.load_state_dict(torch.load(
        args.weights / "intrinsics_head.pth", map_location="cpu", weights_only=False
    ))
    decoder.load_state_dict(torch.load(
        args.weights / "pose.pth", map_location="cpu", weights_only=False
    ))
    encoder, decoder, head = (
        module.cuda().eval() for module in (encoder, decoder, head)
    )

    ratios = []
    principal_points = []
    clips = []
    for dataset in range(1, 6):
        for keyframe in sorted((args.data_root / f"dataset_{dataset}").glob("keyframe_*")):
            paths = sorted((keyframe / "data/left_rectified").glob("*.png"))[
                : args.frames_per_clip
            ]
            target = target_intrinsics(keyframe, args.width, args.height)
            principal_points.append(
                [target[0, 2] / args.width, target[1, 2] / args.height]
            )
            clip_ratios = []
            for path in paths:
                _, tensor = load_rgb(path, (args.width, args.height))
                features = encoder(torch.cat((tensor, tensor))[None].cuda())
                _, _, intermediate = decoder([features])
                predicted = head(intermediate, args.width, args.height)[0, :3, :3]
                predicted = predicted.cpu().numpy().astype(np.float64)
                ratio = target[[0, 1, 0, 1], [0, 1, 2, 2]] / predicted[
                    [0, 1, 0, 1], [0, 1, 2, 2]
                ]
                ratios.append(ratio)
                clip_ratios.append(ratio)
            clips.append({
                "clip": f"d{dataset}k{keyframe.name.split('_')[-1]}",
                "median_ratio": np.median(clip_ratios, axis=0).tolist(),
            })

    ratios = np.asarray(ratios)
    correction = np.median(ratios, axis=0)
    payload = {
        "fit_datasets": [1, 2, 3, 4, 5],
        "samples": len(ratios),
        "multiplicative_correction": correction.tolist(),
        "principal_point_fraction": np.median(
            np.asarray(principal_points), axis=0
        ).tolist(),
        "median_absolute_relative_residual": np.median(
            np.abs(ratios / correction - 1.0), axis=0
        ).tolist(),
        "components": ["fx", "fy", "cx", "cy"],
        "clips": clips,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
