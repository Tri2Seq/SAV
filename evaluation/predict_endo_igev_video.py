"""Predict a stereo video with EndoDAV-conditioned Endo-IGEV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from stereoanyvideo.models.core.endo_igev_video import EndoIGEVVideo


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--left_dir", type=Path, required=True)
    parser.add_argument("--right_dir", type=Path, required=True)
    parser.add_argument("--igev_checkpoint", type=Path, required=True)
    parser.add_argument("--endodav_checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--chunk_len", type=int, default=5)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--valid_iters", type=int, default=32)
    parser.add_argument(
        "--openstereo_root",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/OpenStereo"
        ),
    )
    parser.add_argument(
        "--endodav_root",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/EndoDAV"
        ),
    )
    return parser.parse_args()


def load_image(path):
    image = cv2.cvtColor(
        cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB
    )
    return torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float()


def main():
    args = parse_args()
    adapter = torch.load(args.adapter, map_location="cpu")
    model = EndoIGEVVideo(
        args.igev_checkpoint,
        args.endodav_checkpoint,
        args.openstereo_root,
        args.endodav_root,
        injection=adapter["injection"],
        temporal_mode=adapter.get("temporal_mode", "raw"),
        train_iters=args.valid_iters,
    )
    model.temporal_projection.load_state_dict(adapter["temporal_projection"])
    if adapter.get("local_update") is not None:
        model.igev.update_block.gru04.load_state_dict(
            adapter["local_update"]["gru04"]
        )
        model.igev.update_block.disp_head.load_state_dict(
            adapter["local_update"]["disp_head"]
        )
        model.igev.update_block.mask_feat_4.load_state_dict(
            adapter["local_update"]["mask_feat_4"]
        )
    model.cuda().eval()

    left_paths = sorted(args.left_dir.glob("*.png"))[: args.max_frames]
    right_paths = sorted(args.right_dir.glob("*.png"))[: args.max_frames]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for start in range(0, len(left_paths), args.chunk_len):
            left = torch.stack(
                [load_image(path) for path in left_paths[start:start + args.chunk_len]]
            )
            right = torch.stack(
                [load_image(path) for path in right_paths[start:start + args.chunk_len]]
            )
            native_height, native_width = left.shape[-2:]
            input_width = round(
                native_width * args.input_height / native_height
            )
            left = F.interpolate(
                left,
                size=(args.input_height, input_width),
                mode="bilinear",
                align_corners=False,
            )
            right = F.interpolate(
                right,
                size=(args.input_height, input_width),
                mode="bilinear",
                align_corners=False,
            )
            pad_height = (-args.input_height) % 32
            pad_width = (-input_width) % 32
            left = F.pad(left, (0, pad_width, 0, pad_height), mode="replicate")
            right = F.pad(right, (0, pad_width, 0, pad_height), mode="replicate")
            prediction = model(
                left.unsqueeze(0).cuda(),
                right.unsqueeze(0).cuda(),
            )[-1][0, :, :, :args.input_height, :input_width]
            prediction = F.interpolate(
                prediction,
                size=(native_height, native_width),
                mode="bilinear",
                align_corners=False,
            )
            prediction *= native_width / input_width
            for offset, disparity in enumerate(prediction[:, 0]):
                np.save(
                    args.output_dir / f"disparity_{start + offset:05d}.npy",
                    disparity.cpu().numpy().astype(np.float32),
                )
            print(
                f"{min(start + args.chunk_len, len(left_paths))}/"
                f"{len(left_paths)}",
                flush=True,
            )


if __name__ == "__main__":
    main()
