"""Run MapAnything with a metric stereo anchor on a short SCARED clip."""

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

from propagate_scared_kinematic_memory import load_poses, matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--raw_keyframe_dir", type=Path, required=True)
    parser.add_argument("--prediction_dir", type=Path, required=True)
    parser.add_argument("--source_root", type=Path, required=True)
    parser.add_argument("--model_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=4)
    parser.add_argument("--all_depth", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.source_root))
    from mapanything.models import MapAnything
    from mapanything.utils.image import preprocess_inputs

    calibration = json.loads(
        (args.keyframe_dir / "stereo_calib.json").read_text()
    )
    intrinsics = matrix(calibration, "P1")[:, :3].astype(np.float32)
    rectification_pose = np.eye(4, dtype=np.float64)
    rectification_pose[:3, :3] = matrix(calibration, "R1")
    depth_to_disparity = -matrix(calibration, "P2")[0, 3]
    poses = load_poses(
        args.raw_keyframe_dir / "data/frame_data.tar.gz",
        args.max_frames,
    )
    image_paths = sorted(
        (args.keyframe_dir / "data/left_rectified").glob("*.png")
    )[: args.max_frames]

    views = []
    native_size = None
    for index, image_path in enumerate(image_paths):
        image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
        native_size = image.shape[:2]
        cam2world = np.linalg.inv(poses[index]) @ np.linalg.inv(
            rectification_pose
        )
        cam2world[:3, 3] /= 1000.0
        view = {
            "img": image,
            "intrinsics": intrinsics,
            "camera_poses": cam2world.astype(np.float32),
            "is_metric_scale": torch.tensor([True]),
        }
        if index == 0 or args.all_depth:
            disparity = np.load(
                args.prediction_dir / f"disparity_{index:05d}.npy"
            ).astype(np.float32).squeeze()
            view["depth_z"] = (
                depth_to_disparity / np.maximum(disparity, 1e-6) / 1000.0
            ).astype(np.float32)
        views.append(view)

    views = preprocess_inputs(
        views,
        resolution_set=518,
        norm_type="dinov2",
        patch_size=14,
    )
    device = torch.device("cuda")
    model = MapAnything.from_pretrained(args.model_dir).to(device).eval()
    torch.cuda.synchronize()
    start = time.perf_counter()
    predictions = model.infer(
        views,
        memory_efficient_inference=True,
        use_amp=True,
        amp_dtype="bf16",
        apply_mask=False,
        mask_edges=False,
    )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, prediction in enumerate(predictions):
        depth_m = prediction["depth_z"].permute(0, 3, 1, 2).float()
        depth_m = F.interpolate(
            depth_m,
            size=native_size,
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        disparity = depth_to_disparity / (1000.0 * depth_m.clamp_min(1e-6))
        np.save(
            args.output_dir / f"disparity_{index:05d}.npy",
            disparity.cpu().numpy().astype(np.float32),
        )
    (args.output_dir / "runtime.json").write_text(
        json.dumps(
            {
                "frames": len(predictions),
                "seconds": elapsed,
                "fps": len(predictions) / elapsed,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"{len(predictions)} frames at {len(predictions) / elapsed:.2f} FPS")


if __name__ == "__main__":
    main()
