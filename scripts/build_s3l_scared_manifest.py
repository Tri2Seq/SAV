#!/usr/bin/env python3
"""Build the paper-faithful S3L SCARED manifest.

The script deliberately rejects SCARED D4 and D5. It also resolves the
paper/repository discrepancy for D9: the paper reports 5907 test frames while
the public group_5.txt omits the final 309-frame sequence.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "splits" / "s3l_scared_protocol.json"
IMAGE_DIRS = ("left_rectified", "right_rectified")


def _frame_ids(path: Path) -> list[int]:
    files = sorted(path.glob("*.png"))
    return [int(item.stem) for item in files]


def _clip_record(root: Path, dataset_id: int, keyframe_id: int) -> dict:
    if dataset_id in {4, 5}:
        raise ValueError(f"SCARED dataset_{dataset_id} is excluded by the S3L protocol")

    clip = root / f"dataset_{dataset_id}" / f"keyframe_{keyframe_id}"
    data = clip / "data"
    left_ids = _frame_ids(data / IMAGE_DIRS[0])
    right_ids = _frame_ids(data / IMAGE_DIRS[1])
    if not left_ids or left_ids != right_ids:
        raise RuntimeError(f"Incomplete or misaligned stereo frames in {clip}")
    if left_ids != list(range(left_ids[-1] + 1)):
        raise RuntimeError(f"Non-contiguous frame indices in {clip}")
    calibration = clip / "stereo_calib.json"
    if not calibration.is_file():
        raise RuntimeError(f"Missing stereo calibration: {calibration}")
    return {
        "dataset": dataset_id,
        "keyframe": keyframe_id,
        "frame_count": len(left_ids),
        "first_frame": left_ids[0],
        "last_frame": left_ids[-1],
        "clip_root": str(clip),
        "calibration": str(calibration),
    }


def build_manifest(root: Path) -> dict:
    protocol = json.loads(PROTOCOL_PATH.read_text())
    manifest = {"root": str(root), "train": [], "test": [], "excluded": [4, 5]}
    for split in ("train", "test"):
        for dataset_name, keyframes in protocol[split].items():
            dataset_id = int(dataset_name.split("_")[-1])
            for keyframe_id in keyframes:
                manifest[split].append(_clip_record(root, dataset_id, keyframe_id))

    expected = protocol["expected"]
    observed = {
        "train_videos": len(manifest["train"]),
        "train_frames": sum(item["frame_count"] for item in manifest["train"]),
        "test_videos": len(manifest["test"]),
        "test_frames": sum(item["frame_count"] for item in manifest["test"]),
    }
    if observed != expected:
        raise RuntimeError(f"S3L protocol mismatch: expected {expected}, observed {observed}")
    manifest["counts"] = observed
    manifest["protocol"] = str(PROTOCOL_PATH)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_manifest(args.root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
