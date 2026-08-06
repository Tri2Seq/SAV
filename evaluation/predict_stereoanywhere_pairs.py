"""Run the official Stereo Anywhere SceneFlow model on rectified pairs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


STEREO_ANYWHERE_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/StereoAnywhere"
)
DEFAULT_STEREO_CHECKPOINT = (
    STEREO_ANYWHERE_ROOT / "weights/stereoanywhere_sceneflow.pth"
)
DEFAULT_MONO_CHECKPOINT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/"
    "Depth-Anything-V2/checkpoints/depth_anything_v2_vitl.pth"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left_dir", type=Path, required=True)
    parser.add_argument("--right_dir", type=Path, required=True)
    parser.add_argument(
        "--stereo_checkpoint", type=Path, default=DEFAULT_STEREO_CHECKPOINT
    )
    parser.add_argument(
        "--mono_checkpoint", type=Path, default=DEFAULT_MONO_CHECKPOINT
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--max_frames", type=int, default=0)
    parser.add_argument("--iters", type=int, default=32)
    parser.add_argument("--save_confidence", action="store_true")
    return parser.parse_args()


def model_args(iters: int) -> argparse.Namespace:
    return argparse.Namespace(
        maxdisp=192,
        n_downsample=2,
        n_additional_hourglass=0,
        volume_channels=8,
        vol_downsample=0,
        vol_n_masks=8,
        use_truncate_vol=True,
        mirror_conf_th=0.98,
        mirror_attenuation=0.9,
        use_aggregate_stereo_vol=False,
        use_aggregate_mono_vol=True,
        normal_gain=10,
        lrc_th=1.0,
        mixed_precision=False,
        iters=iters,
    )


def load_image(path: Path) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Could not read {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return (
        torch.from_numpy(np.ascontiguousarray(image))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .cuda()
    )


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(STEREO_ANYWHERE_ROOT))
    from models.stereoanywhere import StereoAnywhere
    from models.depth_anything_v2 import get_depth_anything_v2

    config = model_args(args.iters)
    stereo = torch.nn.DataParallel(StereoAnywhere(config))
    checkpoint = torch.load(args.stereo_checkpoint, map_location="cpu")
    stereo.load_state_dict(checkpoint.get("state_dict", checkpoint), strict=True)
    stereo = stereo.module.cuda().eval()
    mono = get_depth_anything_v2(str(args.mono_checkpoint), encoder="vitl")
    mono = mono.cuda().eval()

    left_paths = sorted(args.left_dir.glob("*.png"))
    right_paths = sorted(args.right_dir.glob("*.png"))
    if args.max_frames > 0:
        left_paths = left_paths[: args.max_frames]
        right_paths = right_paths[: args.max_frames]
    if not left_paths or len(left_paths) != len(right_paths):
        raise RuntimeError(
            f"Pair count mismatch: left={len(left_paths)} right={len(right_paths)}"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for index, (left_path, right_path) in enumerate(zip(left_paths, right_paths)):
            image1 = load_image(left_path)
            image2 = load_image(right_path)
            native_height, native_width = image1.shape[-2:]
            input_width = round(native_width * args.input_height / native_height)
            image1 = F.interpolate(
                image1,
                size=(args.input_height, input_width),
                mode="bilinear",
                align_corners=False,
            )
            image2 = F.interpolate(
                image2,
                size=(args.input_height, input_width),
                mode="bilinear",
                align_corners=False,
            )
            mono_depth = mono.infer_image(
                torch.cat([image1, image2]),
                input_size_width=518,
                input_size_height=518,
            )
            mono_depth = (mono_depth - mono_depth.min()) / (
                mono_depth.max() - mono_depth.min()
            ).clamp_min(1e-8)
            mono1, mono2 = mono_depth[0][None], mono_depth[1][None]

            height, width = image1.shape[-2:]
            pad_height = (((height // 32) + 1) * 32 - height) % 32
            pad_width = (((width // 32) + 1) * 32 - width) % 32
            padding = [
                pad_width // 2,
                pad_width - pad_width // 2,
                pad_height // 2,
                pad_height - pad_height // 2,
            ]
            inputs = [
                F.pad(value, padding, mode="replicate")
                for value in (image1, image2, mono1, mono2)
            ]
            if args.save_confidence:
                output = stereo(*inputs, test_mode=False, iters=args.iters)
                prediction = output[0][-1]
                confidence = output[4][1]
            else:
                prediction, _ = stereo(
                    *inputs, test_mode=True, iters=args.iters
                )
            prediction = -prediction[:, :, padding[2] : prediction.shape[-2] - padding[3] or None,
                                     padding[0] : prediction.shape[-1] - padding[1] or None]
            prediction = F.interpolate(
                prediction.float(),
                size=(native_height, native_width),
                mode="bilinear",
                align_corners=False,
            )
            prediction *= native_width / input_width
            np.save(
                args.output_dir / f"disparity_{index:05d}.npy",
                prediction[0, 0].cpu().numpy().astype(np.float32),
            )
            if args.save_confidence:
                confidence = confidence[
                    :,
                    :,
                    padding[2] : confidence.shape[-2] - padding[3] or None,
                    padding[0] : confidence.shape[-1] - padding[1] or None,
                ]
                confidence = F.interpolate(
                    confidence.float(),
                    size=(native_height, native_width),
                    mode="bilinear",
                    align_corners=False,
                )
                np.save(
                    args.output_dir / f"confidence_{index:05d}.npy",
                    confidence[0, 0].cpu().numpy().astype(np.float32),
                )
            print(f"{index + 1}/{len(left_paths)} {left_path.name}", flush=True)


if __name__ == "__main__":
    main()
