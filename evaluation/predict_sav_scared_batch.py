"""Run one frozen SAV checkpoint on a list of cached SCARED clip names."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from predict_sav_scared import load_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip_root", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--input_height", type=int, default=224)
    parser.add_argument("--iters", type=int, default=2)
    parser.add_argument("--window_len", type=int, default=20)
    parser.add_argument("--save_coarse", action="store_true")
    parser.add_argument("--save_refinement_features", action="store_true")
    parser.add_argument("--wavelet_refiner_checkpoint", type=Path)
    parser.add_argument("--normalized_correlation", action="store_true")
    parser.add_argument("--raw_correlation_gain", action="store_true")
    parser.add_argument("--igev_geometry_checkpoint", type=Path)
    parser.add_argument(
        "--openstereo_root",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/OpenStereo"
        ),
    )
    parser.add_argument(
        "--upsampling_mode",
        choices=("native", "spatial_center", "spatial_marginal"),
        default="native",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from stereoanyvideo.models.stereoanyvideo_model import StereoAnyVideoModel
    from stereoanyvideo.models.core.wavelet_refinement import WTRefine

    model = StereoAnyVideoModel(
        model_weights=str(args.checkpoint),
        normalized_correlation=args.normalized_correlation,
        raw_correlation_gain=args.raw_correlation_gain,
        igev_geometry_checkpoint=(
            str(args.igev_geometry_checkpoint)
            if args.igev_geometry_checkpoint is not None
            else ""
        ),
        openstereo_root=str(args.openstereo_root),
    ).eval()
    model.model.upsampling_mode = args.upsampling_mode
    refiner = None
    if args.wavelet_refiner_checkpoint is not None:
        refiner = WTRefine().cuda().eval()
        state = torch.load(args.wavelet_refiner_checkpoint, map_location="cpu")
        refiner.load_state_dict(state.get("model", state))
    for clip_dir in sorted(args.clip_root.iterdir()):
        if not clip_dir.is_dir():
            continue
        dataset, keyframe = clip_dir.name.split("_")
        keyframe_dir = (
            args.data_root
            / f"dataset_{dataset.removeprefix('d')}"
            / f"keyframe_{keyframe.removeprefix('k')}"
        )
        output_dir = args.output_root / clip_dir.name
        if len(list(output_dir.glob("disparity_*.npy"))) >= args.max_frames:
            print(f"Skipping {clip_dir.name}")
            continue

        video = load_video(keyframe_dir, args.max_frames, "none", 32.0)
        num_frames, _, _, native_height, native_width = video.shape
        input_width = round(native_width * args.input_height / native_height)
        resized = F.interpolate(
            video.flatten(0, 1),
            size=(args.input_height, input_width),
            mode="bilinear",
            align_corners=False,
        ).unflatten(0, (num_frames, 2))
        with torch.inference_mode():
            predictions = model.model.forward_batch_test(
                {"stereo_video": resized},
                iters=args.iters,
                return_native_features=(
                    args.save_coarse
                    or args.save_refinement_features
                    or refiner is not None
                ),
                window_size=args.window_len,
            )
            disparity = predictions["disparity"].float()
            coarse = (
                predictions["native_features"]["coarse_flow"][:, :1].abs().float()
                if args.save_coarse
                else None
            )
            refinement_features = (
                predictions["native_features"]["vda"].float()
                if args.save_refinement_features
                else None
            )
        disparity = F.interpolate(
            disparity,
            size=(native_height, native_width),
            mode="bilinear",
            align_corners=False,
        )
        disparity *= native_width / input_width
        if refiner is not None:
            feature = predictions["native_features"]["vda"].half().float()
            refinement_size = (feature.shape[-2] * 4, feature.shape[-1] * 4)
            native_to_refinement = refinement_size[1] / native_width
            refinement_input = F.interpolate(
                disparity,
                size=refinement_size,
                mode="bilinear",
                align_corners=False,
            )[:, 0] * native_to_refinement
            with torch.inference_mode():
                disparity = refiner(
                    feature.cuda(),
                    refinement_input.cuda(),
                )[:, None].cpu()
            disparity = F.interpolate(
                disparity,
                size=(native_height, native_width),
                mode="bilinear",
                align_corners=False,
            )
            disparity /= native_to_refinement

        output_dir.mkdir(parents=True, exist_ok=True)
        for index, prediction in enumerate(disparity):
            np.save(
                output_dir / f"disparity_{index:05d}.npy",
                prediction[0].cpu().numpy().astype(np.float32),
            )
            if coarse is not None:
                np.save(
                    output_dir / f"coarse_disparity_{index:05d}.npy",
                    coarse[index, 0].cpu().numpy().astype(np.float32),
                )
            if refinement_features is not None:
                np.save(
                    output_dir / f"vda_feature_{index:05d}.npy",
                    refinement_features[index].cpu().numpy().astype(np.float16),
                )
        print(f"Wrote {num_frames} predictions for {clip_dir.name}", flush=True)


if __name__ == "__main__":
    main()
