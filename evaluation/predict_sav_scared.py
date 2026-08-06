"""Run StereoAnyVideo on one continuous SCARED rectified keyframe sequence."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/StereoAnyVideo_MIX.pth"),
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--flow_init_dir", type=Path)
    parser.add_argument("--max_frames", type=int, default=30)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument(
        "--depth_backbone",
        choices=(
            "vda",
            "vda_base",
            "vda_static",
            "vda_static_fusion",
            "vda_wide",
            "streamvggt",
            "cut3r",
        ),
        default="vda",
    )
    parser.add_argument(
        "--vda_base_checkpoint",
        default=(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/"
            "weights/video_depth_anything/video_depth_anything_vitb.pth"
        ),
    )
    parser.add_argument(
        "--vda_static_checkpoint",
        default=(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/"
            "weights/depth_anything_v2_vits.pth"
        ),
    )
    parser.add_argument(
        "--streamvggt_state_mode",
        choices=("ordered", "no_history", "singleton"),
        default="ordered",
    )
    parser.add_argument(
        "--streamvggt_source",
        default=(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/"
            "StreamVGGT"
        ),
    )
    parser.add_argument(
        "--streamvggt_checkpoint",
        default=(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/"
            "weights/streamvggt/model.safetensors"
        ),
    )
    parser.add_argument(
        "--cut3r_state_mode",
        choices=("stateful", "reset_history"),
        default="stateful",
    )
    parser.add_argument(
        "--cut3r_source",
        default=(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/CUT3R"
        ),
    )
    parser.add_argument(
        "--cut3r_checkpoint",
        default=(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/"
            "weights/cut3r/cut3r_512_dpt_4_64.pth"
        ),
    )
    parser.add_argument(
        "--window_size",
        type=int,
        default=0,
        help="non-overlapping direct-core window; 0 uses SAV sliding inference",
    )
    parser.add_argument("--vda_lora_rank", type=int, default=0)
    parser.add_argument("--vda_lora_alpha", type=float, default=16.0)
    parser.add_argument("--endodav_ssb_checkpoint", type=Path)
    parser.add_argument("--correlation_adapter_rank", type=int, default=0)
    parser.add_argument("--correlation_adapter_scale", type=float, default=1.0)
    parser.add_argument("--dichromatic_correlation", action="store_true")
    parser.add_argument("--normalized_correlation", action="store_true")
    parser.add_argument("--raw_correlation_gain", action="store_true")
    parser.add_argument("--radiometric_transport_gate", action="store_true")
    parser.add_argument(
        "--candidate_radiometric_transport",
        action="store_true",
    )
    parser.add_argument(
        "--radiometric_correction",
        choices=("none", "global_gain", "local_gain"),
        default="none",
    )
    parser.add_argument("--local_sigma", type=float, default=32.0)
    return parser.parse_args()


def correct_right_radiometry(
    left: np.ndarray,
    right: np.ndarray,
    mode: str,
    local_sigma: float,
) -> np.ndarray:
    if mode == "none":
        return right
    left_luminance = left.astype(np.float32).mean(-1)
    right_luminance = right.astype(np.float32).mean(-1)
    if mode == "global_gain":
        gain = left_luminance.mean() / max(right_luminance.mean(), 1.0)
    else:
        left_field = cv2.GaussianBlur(left_luminance, (0, 0), local_sigma)
        right_field = cv2.GaussianBlur(right_luminance, (0, 0), local_sigma)
        gain = left_field / np.maximum(right_field, 1.0)
    gain = np.clip(gain, 0.5, 2.0)
    if np.ndim(gain) == 2:
        gain = gain[..., None]
    return np.clip(right.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def load_video(
    keyframe_dir: Path,
    max_frames: int,
    radiometric_correction: str,
    local_sigma: float,
) -> torch.Tensor:
    data_dir = keyframe_dir / "data"
    left_paths = sorted((data_dir / "left_rectified").glob("*.png"))[:max_frames]
    right_paths = sorted((data_dir / "right_rectified").glob("*.png"))[:max_frames]
    if not left_paths or len(left_paths) != len(right_paths):
        raise RuntimeError(
            f"Rectified pair count mismatch: left={len(left_paths)} "
            f"right={len(right_paths)}"
        )
    frames = []
    for left_path, right_path in zip(left_paths, right_paths):
        pair = []
        images = []
        for path in (left_path, right_path):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise IOError(f"Could not read {path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            images.append(image)
        images[1] = correct_right_radiometry(
            images[0], images[1], radiometric_correction, local_sigma
        )
        for image in images:
            pair.append(
                torch.from_numpy(np.ascontiguousarray(image))
                .permute(2, 0, 1)
                .float()
            )
        frames.append(torch.stack(pair))
    return torch.stack(frames)


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from stereoanyvideo.models.stereoanyvideo_model import StereoAnyVideoModel

    video = load_video(
        args.keyframe_dir,
        args.max_frames,
        args.radiometric_correction,
        args.local_sigma,
    )
    num_frames, _, _, native_height, native_width = video.shape
    input_width = round(native_width * args.input_height / native_height)
    resized = F.interpolate(
        video.flatten(0, 1),
        size=(args.input_height, input_width),
        mode="bilinear",
        align_corners=False,
    ).unflatten(0, (num_frames, 2))
    flow_init = None
    if args.flow_init_dir is not None:
        flow_paths = sorted(args.flow_init_dir.glob("disparity_*.npy"))
        if len(flow_paths) < num_frames:
            raise RuntimeError(
                f"Need {num_frames} initial disparities, found {len(flow_paths)}"
            )
        flow_init = torch.from_numpy(
            np.stack(
                [
                    np.load(path).astype(np.float32).squeeze()
                    for path in flow_paths[:num_frames]
                ]
            )
        )[:, None]
        flow_init = F.interpolate(
            flow_init,
            size=(args.input_height, input_width),
            mode="bilinear",
            align_corners=False,
        )
        flow_init *= input_width / native_width
        flow_init = torch.cat(
            [flow_init, torch.zeros_like(flow_init)], dim=1
        )

    model = StereoAnyVideoModel(
        model_weights=str(args.checkpoint),
        vda_lora_rank=args.vda_lora_rank,
        vda_lora_alpha=args.vda_lora_alpha,
        correlation_adapter_rank=args.correlation_adapter_rank,
        correlation_adapter_scale=args.correlation_adapter_scale,
        dichromatic_correlation=args.dichromatic_correlation,
        normalized_correlation=args.normalized_correlation,
        raw_correlation_gain=args.raw_correlation_gain,
        radiometric_transport_gate=args.radiometric_transport_gate,
        candidate_radiometric_transport=args.candidate_radiometric_transport,
        depth_backbone=args.depth_backbone,
        vda_base_checkpoint=args.vda_base_checkpoint,
        vda_static_checkpoint=args.vda_static_checkpoint,
        streamvggt_state_mode=args.streamvggt_state_mode,
        streamvggt_source=args.streamvggt_source,
        streamvggt_checkpoint=args.streamvggt_checkpoint,
        cut3r_state_mode=args.cut3r_state_mode,
        cut3r_source=args.cut3r_source,
        cut3r_checkpoint=args.cut3r_checkpoint,
    ).eval()
    if args.endodav_ssb_checkpoint is not None:
        from stereoanyvideo.models.core.lora import apply_endodav_ssb

        adapted = apply_endodav_ssb(
            model.model.depthnet.depthanything,
            str(args.endodav_ssb_checkpoint),
        )
        print(f"Applied EndoDAV SSB to {len(adapted)} VDA MLP projections")
    with torch.inference_mode():
        if args.window_size > 0:
            if flow_init is not None:
                raise ValueError("Direct windows do not support flow initialization")
            if num_frames % args.window_size:
                raise ValueError(
                    f"{num_frames} frames are not divisible by "
                    f"window_size={args.window_size}"
                )
            windows = []
            for start in range(0, num_frames, args.window_size):
                window = resized[start : start + args.window_size]
                prediction = model.model(
                    window[:, 0][None].cuda(),
                    window[:, 1][None].cuda(),
                    iters=args.iters,
                    test_mode=True,
                )
                windows.append(prediction[:, 0].abs().cpu())
            disparity = torch.cat(windows).float()
        else:
            disparity = model(
                {"stereo_video": resized},
                iters=args.iters,
                flow_init=flow_init,
            )["disparity"].float()
    if disparity.shape[0] != num_frames:
        raise RuntimeError(
            f"StereoAnyVideo returned {disparity.shape[0]} predictions for "
            f"{num_frames} frames"
        )
    disparity = F.interpolate(
        disparity,
        size=(native_height, native_width),
        mode="bilinear",
        align_corners=False,
    )
    disparity *= native_width / input_width

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, prediction in enumerate(disparity):
        np.save(
            args.output_dir / f"disparity_{index:05d}.npy",
            prediction[0].cpu().numpy().astype(np.float32),
        )
    print(f"Wrote {num_frames} disparity predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
