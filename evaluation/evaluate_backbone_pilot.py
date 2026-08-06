"""Matched five-frame evaluation for the StreamVGGT backbone pilot."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stereoanyvideo.models.core.stereoanyvideo import StereoAnyVideo
from stereoanyvideo.models.core.cut3r_features import (
    attachment_valid_mask,
    cut3r_geometry,
    spatially_match_vda,
)


SCARED_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared_processed"
)
DEVELOPMENT = ((3, 3), (4, 3), (5, 1))
CONFIRMATION_D6 = tuple((6, keyframe_id) for keyframe_id in range(1, 5))
CONFIRMATION_D7 = tuple((7, keyframe_id) for keyframe_id in range(1, 5))
DISPARITY_SCALE = 128.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--depth_backbone",
        choices=("vda", "vda_wide", "streamvggt", "cut3r"),
        required=True,
    )
    parser.add_argument(
        "--streamvggt_state_mode",
        choices=("ordered", "no_history", "singleton"),
        default="ordered",
    )
    parser.add_argument(
        "--streamvggt_source",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/"
            "StreamVGGT"
        ),
    )
    parser.add_argument(
        "--streamvggt_checkpoint",
        type=Path,
        default=Path(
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
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/CUT3R"
        ),
    )
    parser.add_argument(
        "--cut3r_checkpoint",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/"
            "weights/cut3r/cut3r_512_dpt_4_64.pth"
        ),
    )
    parser.add_argument(
        "--cohort",
        choices=("development", "confirmation_d6", "confirmation_d7"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input_height", type=int, default=256)
    parser.add_argument("--window_size", type=int, default=5)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--iters", type=int, default=20)
    return parser.parse_args()


def load_sav(path: Path, args: argparse.Namespace) -> StereoAnyVideo:
    model = StereoAnyVideo(mixed_precision=False)
    if args.depth_backbone == "vda_wide":
        model.depthnet.enable_vda_wide()
    elif args.depth_backbone == "cut3r":
        model.depthnet.enable_cut3r(
            source_root=args.cut3r_source,
            checkpoint=args.cut3r_checkpoint,
            state_mode=args.cut3r_state_mode,
            device=torch.device("cuda"),
        )
    state = torch.load(path, map_location="cpu", weights_only=False)
    state = state.get("model", state)
    state = state.get("state_dict", state)
    if next(iter(state)).startswith("module."):
        state = {
            key.removeprefix("module."): value
            for key, value in state.items()
        }
    model.load_state_dict(state, strict=True)
    return model.cuda().eval()


def read_sequence(
    dataset_id: int,
    keyframe_id: int,
    max_frames: int,
) -> tuple[torch.Tensor, list[np.ndarray], float]:
    keyframe_dir = (
        SCARED_ROOT
        / f"dataset_{dataset_id}"
        / f"keyframe_{keyframe_id}"
    )
    data_dir = keyframe_dir / "data"
    left = sorted((data_dir / "left_rectified").glob("*.png"))[:max_frames]
    right = sorted((data_dir / "right_rectified").glob("*.png"))[:max_frames]
    disparity = sorted((data_dir / "disparity").glob("*.png"))[:max_frames]
    if not (
        len(left) == len(right) == len(disparity) == max_frames
    ):
        raise RuntimeError(
            f"d{dataset_id}k{keyframe_id} requires exactly {max_frames} "
            f"frames, got L{len(left)} R{len(right)} D{len(disparity)}"
        )

    frames = []
    targets = []
    for left_path, right_path, disparity_path in zip(
        left, right, disparity
    ):
        pair = []
        for image_path in (left_path, right_path):
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise IOError(f"Could not read {image_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pair.append(
                torch.from_numpy(np.ascontiguousarray(image))
                .permute(2, 0, 1)
                .float()
            )
        frames.append(torch.stack(pair))
        raw = cv2.imread(str(disparity_path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise IOError(f"Could not read {disparity_path}")
        targets.append(raw.astype(np.float32) / DISPARITY_SCALE)

    calibration = json.loads(
        (keyframe_dir / "stereo_calib.json").read_text()
    )
    depth_to_disparity = -float(calibration["P2"]["data"][3])
    return torch.stack(frames), targets, depth_to_disparity


def predict_sequence(
    model: StereoAnyVideo,
    video: torch.Tensor,
    input_height: int,
    window_size: int,
    iters: int,
) -> tuple[torch.Tensor, float, float]:
    frames, _, _, native_height, native_width = video.shape
    if frames % window_size:
        raise ValueError(
            f"{frames} frames are not divisible by window_size={window_size}"
        )
    input_width = round(native_width * input_height / native_height)
    if input_height % 32 or input_width % 32:
        raise ValueError(
            f"Input {(input_height, input_width)} must be divisible by 32"
        )
    resized = F.interpolate(
        video.flatten(0, 1),
        size=(input_height, input_width),
        mode="bilinear",
        align_corners=False,
    ).unflatten(0, (frames, 2))

    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    predictions = []
    with torch.inference_mode():
        for start in range(0, frames, window_size):
            window = resized[start : start + window_size]
            prediction = model(
                window[:, 0][None].cuda(),
                window[:, 1][None].cuda(),
                iters=iters,
                test_mode=True,
            )
            predictions.append(prediction[:, 0].abs().cpu())
    elapsed = time.perf_counter() - started
    peak_memory = torch.cuda.max_memory_allocated() / 2**30
    prediction = torch.cat(predictions)
    prediction = F.interpolate(
        prediction,
        size=(native_height, native_width),
        mode="bilinear",
        align_corners=False,
    )
    prediction *= native_width / input_width
    return prediction[:, 0], elapsed, peak_memory


def sequence_metrics(
    prediction: torch.Tensor,
    targets: list[np.ndarray],
    depth_to_disparity: float,
    roi: np.ndarray | None = None,
) -> dict:
    per_frame = []
    depths = []
    target_depths = []
    masks = []
    for frame_prediction, target in zip(prediction.numpy(), targets):
        valid = (
            (target > 0)
            & np.isfinite(frame_prediction)
            & (frame_prediction > 0)
        )
        if roi is not None:
            valid &= roi
        error = np.abs(frame_prediction[valid] - target[valid])
        depth = depth_to_disparity / np.maximum(frame_prediction, 1e-6)
        target_depth = depth_to_disparity / np.maximum(target, 1e-6)
        depth_error = np.abs(depth[valid] - target_depth[valid])
        per_frame.append(
            {
                "epe_px": float(error.mean()),
                "bad2_pct": float((error > 2).mean() * 100),
                "mae_mm": float(depth_error.mean()),
                "absrel": float(
                    np.mean(
                        depth_error
                        / np.maximum(target_depth[valid], 1e-6)
                    )
                ),
            }
        )
        depths.append(depth)
        target_depths.append(target_depth)
        masks.append(valid)

    temporal_errors = []
    for frame_index in range(len(depths) - 1):
        valid = masks[frame_index] & masks[frame_index + 1]
        predicted_delta = (
            depths[frame_index + 1][valid]
            - depths[frame_index][valid]
        )
        target_delta = (
            target_depths[frame_index + 1][valid]
            - target_depths[frame_index][valid]
        )
        temporal_errors.append(
            float(np.mean(np.abs(predicted_delta - target_delta)))
        )

    summary = {
        key: float(np.mean([row[key] for row in per_frame]))
        for key in ("epe_px", "bad2_pct", "mae_mm", "absrel")
    }
    summary["dtce_mm"] = float(np.mean(temporal_errors))
    return {
        "summary": summary,
        "per_frame": per_frame,
        "per_transition_dtce_mm": temporal_errors,
    }


def common_valid_roi(
    input_height: int,
    input_width: int,
    native_height: int,
    native_width: int,
) -> np.ndarray:
    geometry = cut3r_geometry(input_height, input_width)
    y, x = torch.meshgrid(
        torch.arange(input_height, dtype=torch.float64),
        torch.arange(input_width, dtype=torch.float64),
        indexing="ij",
    )
    ramps = torch.stack((x, y)).unsqueeze(0)
    _, valid = spatially_match_vda(ramps, geometry)
    feature_valid = attachment_valid_mask(valid)
    native_valid = F.interpolate(
        feature_valid.float(),
        size=(native_height, native_width),
        mode="nearest",
    )
    return native_valid[0, 0].bool().numpy()


def main() -> None:
    args = parse_args()
    if args.max_frames != 20 or args.window_size != 5:
        raise ValueError("The frozen pilot protocol requires 20 frames and T=5")
    cohorts = {
        "development": DEVELOPMENT,
        "confirmation_d6": CONFIRMATION_D6,
        "confirmation_d7": CONFIRMATION_D7,
    }
    sequences = cohorts[args.cohort]
    expected_names = {
        f"d{dataset_id}k{keyframe_id}"
        for dataset_id, keyframe_id in sequences
    }
    actual_names = {
        f"d{dataset_id}k{keyframe_id}"
        for dataset_id, keyframe_id in sequences
    }
    if actual_names != expected_names:
        raise RuntimeError(
            f"Unexpected {args.cohort} cohort: {sorted(actual_names)}"
        )
    expected_count = 3 if args.cohort == "development" else 4
    if len(sequences) != expected_count:
        raise RuntimeError(
            f"{args.cohort} must contain exactly {expected_count} keyframes"
        )

    model = load_sav(args.checkpoint, args)
    if args.depth_backbone == "streamvggt":
        model.depthnet.enable_streamvggt(
            source_root=args.streamvggt_source,
            checkpoint=args.streamvggt_checkpoint,
            state_mode=args.streamvggt_state_mode,
            device=torch.device("cuda"),
        )

    results = {}
    for dataset_id, keyframe_id in sequences:
        name = f"d{dataset_id}k{keyframe_id}"
        video, targets, depth_to_disparity = read_sequence(
            dataset_id, keyframe_id, args.max_frames
        )
        prediction, elapsed, peak_memory = predict_sequence(
            model,
            video,
            args.input_height,
            args.window_size,
            args.iters,
        )
        metrics = sequence_metrics(
            prediction, targets, depth_to_disparity
        )
        roi = common_valid_roi(
            args.input_height,
            round(video.shape[-1] * args.input_height / video.shape[-2]),
            video.shape[-2],
            video.shape[-1],
        )
        valid_roi_metrics = sequence_metrics(
            prediction,
            targets,
            depth_to_disparity,
            roi=roi,
        )
        metrics["valid_roi_summary"] = valid_roi_metrics["summary"]
        metrics["valid_roi_per_frame"] = valid_roi_metrics["per_frame"]
        metrics["valid_roi_per_transition_dtce_mm"] = (
            valid_roi_metrics["per_transition_dtce_mm"]
        )
        metrics["valid_roi_fraction"] = float(roi.mean())
        metrics["inference_seconds"] = elapsed
        metrics["peak_memory_gib"] = peak_memory
        results[name] = metrics
        print(json.dumps({"sequence": name, **metrics["summary"]}), flush=True)

    macro = {
        key: float(
            np.mean([result["summary"][key] for result in results.values()])
        )
        for key in ("epe_px", "bad2_pct", "mae_mm", "absrel", "dtce_mm")
    }
    valid_roi_macro = {
        key: float(
            np.mean(
                [
                    result["valid_roi_summary"][key]
                    for result in results.values()
                ]
            )
        )
        for key in ("epe_px", "bad2_pct", "mae_mm", "absrel", "dtce_mm")
    }
    output = {
        "protocol": {
            "cohort": args.cohort,
            "sequences": sorted(actual_names),
            "input_height": args.input_height,
            "window_size": args.window_size,
            "max_frames": args.max_frames,
            "iters": args.iters,
            "aggregation": "equal-sequence macro mean",
        },
        "model": {
            "checkpoint": str(args.checkpoint),
            "depth_backbone": args.depth_backbone,
            "streamvggt_state_mode": args.streamvggt_state_mode,
            "cut3r_state_mode": args.cut3r_state_mode,
        },
        "macro": macro,
        "valid_roi_macro": valid_roi_macro,
        "sequences": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        json.dumps(
            {"macro": macro, "valid_roi_macro": valid_roi_macro},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
