"""Materialise reliable SCARED keyframe neighbourhoods as short left videos."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


DEFAULT_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared_processed"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--dataset_ids", type=int, nargs="+", default=[8, 9])
    parser.add_argument("--max_frames", type=int, default=40)
    parser.add_argument("--fps", type=float, default=25.0)
    return parser.parse_args()


def write_video(frame_paths: list[Path], output_path: Path, fps: float) -> None:
    first = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise IOError(f"Could not read {frame_paths[0]}")
    height, width = first.shape[:2]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise IOError(f"Could not open video writer for {output_path}")
    try:
        for path in frame_paths:
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None:
                raise IOError(f"Could not read {path}")
            writer.write(frame)
    finally:
        writer.release()


def main() -> None:
    args = parse_args()
    count = 0
    for dataset_id in args.dataset_ids:
        dataset_dir = args.root / f"dataset_{dataset_id}"
        for keyframe_dir in sorted(dataset_dir.glob("keyframe_*")):
            frames = sorted((keyframe_dir / "data" / "left_rectified").glob("*.png"))
            if len(frames) < args.max_frames:
                continue
            output = (
                args.output_root
                / f"dataset_{dataset_id}"
                / f"{keyframe_dir.name}.mp4"
            )
            write_video(frames[: args.max_frames], output, args.fps)
            count += 1
            print(f"Wrote {args.max_frames} frames to {output}")
    print(f"Prepared {count} SCARED clips")


if __name__ == "__main__":
    main()
