"""Warp stereo disparity with EndoDAV's pretrained endoscopic RGB registration."""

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
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--prediction_dir", type=Path, required=True)
    parser.add_argument("--endodav_root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--innovation_scale", type=float, default=0.25)
    parser.add_argument("--max_delta", type=float, default=4.0)
    return parser.parse_args()


def load_rgb(path: Path, size: tuple[int, int]) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Could not read {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.endodav_root))
    import models.decoders as decoders
    import models.encoders as encoders
    from utils.layers import SpatialTransformer

    encoder = encoders.ResnetEncoder(18, False, 2)
    decoder = decoders.PositionDecoder(encoder.num_ch_enc, range(4))
    encoder.load_state_dict(torch.load(
        args.weights / "position_encoder.pth", map_location="cpu",
        weights_only=False,
    ))
    decoder.load_state_dict(torch.load(
        args.weights / "position.pth", map_location="cpu", weights_only=False,
    ))
    encoder, decoder = (module.cuda().eval() for module in (encoder, decoder))
    transformer = SpatialTransformer((args.height, args.width)).cuda()

    image_paths = sorted(
        (args.keyframe_dir / "data/left_rectified").glob("*.png")
    )[: args.max_frames]
    images = [load_rgb(path, (args.width, args.height)) for path in image_paths]
    predictions = sorted(args.prediction_dir.glob("disparity_*.npy"))[
        : args.max_frames
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    coverages = [0.0]
    np.save(args.output_dir / predictions[0].name, np.load(predictions[0]))
    with torch.inference_mode():
        for index in range(1, len(predictions)):
            pair = torch.cat((images[index - 1], images[index]))[None].cuda()
            flow = decoder(encoder(pair))[("position", 0)]
            flow = F.interpolate(
                flow, (args.height, args.width), mode="bilinear",
                align_corners=True,
            )
            current = np.load(predictions[index]).astype(np.float32).squeeze()
            previous = np.load(predictions[index - 1]).astype(np.float32).squeeze()
            native_height, native_width = current.shape
            small = cv2.resize(
                previous, (args.width, args.height), interpolation=cv2.INTER_LINEAR
            ) * args.width / native_width
            small = torch.from_numpy(small)[None, None].cuda()
            warped = transformer(small, flow)[0, 0].cpu().numpy()
            warped = cv2.resize(
                warped, (native_width, native_height), interpolation=cv2.INTER_LINEAR
            ) * native_width / args.width
            delta = warped - current
            mask = np.isfinite(warped) & (warped > 0) & (
                np.abs(delta) <= args.max_delta
            )
            output = current.copy()
            output[mask] += args.innovation_scale * delta[mask]
            np.save(args.output_dir / predictions[index].name, output)
            coverages.append(float(mask.mean()))
            print(
                f"{index:04d} flow={flow.square().sum(1).sqrt().mean().item():.4f} "
                f"coverage={mask.mean():.4f}", flush=True,
            )
    metadata = {
        "input_contract": "stereo RGB video only; no calibration or recorded pose",
        "module": "EndoDAV pretrained position_encoder + position",
        "innovation_scale": args.innovation_scale,
        "max_delta": args.max_delta,
        "mean_coverage": float(np.mean(coverages)),
    }
    (args.output_dir / "endodav_position_memory.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
