"""Export SCARED robot poses in the rectified direct-relative convention."""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--raw_keyframe_dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def matrix(calibration: dict, name: str) -> np.ndarray:
    item = calibration[name]
    return np.asarray(item["data"], dtype=np.float64).reshape(
        item["rows"], item["cols"]
    )


def main() -> None:
    args = parse_args()
    calibration = json.loads(
        (args.keyframe_dir / "stereo_calib.json").read_text()
    )
    rectification = np.eye(4, dtype=np.float64)
    rectification[:3, :3] = matrix(calibration, "R1")
    poses = []
    archive_path = args.raw_keyframe_dir / "data" / "frame_data.tar.gz"
    with tarfile.open(archive_path, "r:gz") as archive:
        for index in range(args.max_frames):
            member = archive.extractfile(f"frame_data{index:06d}.json")
            if member is None:
                raise RuntimeError(f"Missing robot pose {index}")
            poses.append(
                np.asarray(
                    json.loads(member.read())["camera-pose"],
                    dtype=np.float64,
                )
            )
    anchor_inverse = np.linalg.inv(poses[0])
    rectification_inverse = np.linalg.inv(rectification)
    relative = np.stack(
        [
            rectification @ pose @ anchor_inverse @ rectification_inverse
            for pose in poses
        ]
    )
    left_paths = sorted(
        [
            *(args.keyframe_dir / "data" / "left_rectified").glob("*.png"),
            *(args.keyframe_dir / "data" / "left_rectified").glob("*.jpg"),
        ]
    )[: args.max_frames]
    if len(left_paths) != args.max_frames:
        raise RuntimeError("Frame count does not match max_frames")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        poses=relative,
        valid=np.ones(args.max_frames, dtype=bool),
        frame_names=np.asarray([path.name for path in left_paths]),
        rectification_left=rectification,
        convention=np.asarray("rectified anchor left -> rectified current left"),
    )
    print(f"Wrote {len(relative)} direct relative poses to {args.output}")


if __name__ == "__main__":
    main()
