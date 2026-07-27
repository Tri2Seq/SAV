"""Render an all-clips SCARED depth and error comparison video."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


SCARED_DISPARITY_SCALE = 128.0
TILE_SIZE = (480, 384)
HEADER_HEIGHT = 48


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scared_root", type=Path, required=True)
    parser.add_argument("--base_root", type=Path, required=True)
    parser.add_argument("--direct_root", type=Path, required=True)
    parser.add_argument("--lfrp_root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=float, default=8.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", type=Path, required=True)
    return parser.parse_args()


def colorize(values, valid, low, high, colormap=cv2.COLORMAP_TURBO):
    normalized = np.clip((values - low) / max(high - low, 1e-6), 0, 1)
    colored = cv2.applyColorMap(
        np.round(normalized * 255).astype(np.uint8), colormap
    )
    colored[~valid] = 0
    return colored


def label_panel(image, label):
    image = cv2.resize(image, TILE_SIZE, interpolation=cv2.INTER_AREA)
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (TILE_SIZE[0], 34), (0, 0, 0), -1)
    image = cv2.addWeighted(overlay, 0.72, image, 0.28, 0)
    cv2.putText(
        image,
        label,
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return image


def load_prediction_stack(directory, count):
    paths = sorted(directory.glob("disparity_*.npy"))[:count]
    if len(paths) != count:
        raise RuntimeError(f"Expected {count} predictions in {directory}")
    return np.stack(
        [np.load(path).astype(np.float32).squeeze() for path in paths]
    )


def render_clip(args, dataset, keyframe):
    clip_root = (
        args.scared_root / f"dataset_{dataset}" / f"keyframe_{keyframe}"
    )
    data_root = clip_root / "data"
    rgb_paths = sorted((data_root / "left_rectified").glob("*.png"))[:20]
    gt_paths = sorted((data_root / "disparity").glob("*.png"))[:20]
    count = min(len(rgb_paths), len(gt_paths), 20)
    if count != 20:
        raise RuntimeError(f"Expected 20 frames in {clip_root}")

    base = load_prediction_stack(
        args.base_root / f"dataset_{dataset}" / f"keyframe_{keyframe}",
        count,
    )
    direct = load_prediction_stack(
        args.direct_root / f"d{dataset}_k{keyframe}", count
    )
    lfrp = load_prediction_stack(
        args.lfrp_root / f"d{dataset}_k{keyframe}", count
    )
    gt_disparity = np.stack(
        [
            cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32)
            / SCARED_DISPARITY_SCALE
            for path in gt_paths
        ]
    )
    calibration = json.loads((clip_root / "stereo_calib.json").read_text())
    depth_to_disparity = -float(calibration["P2"]["data"][3])
    valid = gt_disparity > 0
    gt_depth = depth_to_disparity / np.maximum(gt_disparity, 1e-6)
    base_depth = depth_to_disparity / np.maximum(base, 1e-6)
    direct_depth = depth_to_disparity / np.maximum(direct, 1e-6)
    lfrp_depth = depth_to_disparity / np.maximum(lfrp, 1e-6)
    valid &= (
        np.isfinite(base_depth)
        & np.isfinite(direct_depth)
        & np.isfinite(lfrp_depth)
    )
    depth_low, depth_high = np.percentile(gt_depth[valid], [2, 98])
    errors = [
        np.abs(prediction - gt_depth)
        for prediction in (base_depth, direct_depth, lfrp_depth)
    ]
    error_high = max(
        1.0,
        float(np.percentile(np.concatenate([error[valid] for error in errors]), 98)),
    )
    improvement = errors[0] - errors[2]
    improvement_limit = max(
        0.5, float(np.percentile(np.abs(improvement[valid]), 98))
    )

    frames = []
    for index, rgb_path in enumerate(rgb_paths):
        rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        panels = [
            label_panel(rgb, "Left RGB"),
            label_panel(
                colorize(
                    gt_depth[index],
                    valid[index],
                    depth_low,
                    depth_high,
                ),
                f"GT depth [{depth_low:.0f}, {depth_high:.0f}] mm",
            ),
            label_panel(
                colorize(
                    base_depth[index],
                    valid[index],
                    depth_low,
                    depth_high,
                ),
                "Released SAV depth",
            ),
            label_panel(
                colorize(
                    direct_depth[index],
                    valid[index],
                    depth_low,
                    depth_high,
                ),
                "Direct FT depth",
            ),
            label_panel(
                colorize(
                    lfrp_depth[index],
                    valid[index],
                    depth_low,
                    depth_high,
                ),
                "Gaussian-5 LFRP depth",
            ),
            label_panel(
                colorize(
                    improvement[index],
                    valid[index],
                    -improvement_limit,
                    improvement_limit,
                    cv2.COLORMAP_JET,
                ),
                (
                    "LFRP benefit "
                    f"[+-{improvement_limit:.1f}] mm (red=better)"
                ),
            ),
            label_panel(
                colorize(
                    errors[0][index], valid[index], 0, error_high
                ),
                f"SAV |error| [0, {error_high:.1f}] mm",
            ),
            label_panel(
                colorize(
                    errors[1][index], valid[index], 0, error_high
                ),
                f"Direct |error| [0, {error_high:.1f}] mm",
            ),
            label_panel(
                colorize(
                    errors[2][index], valid[index], 0, error_high
                ),
                f"LFRP |error| [0, {error_high:.1f}] mm",
            ),
        ]
        grid = np.vstack(
            [
                np.hstack(panels[0:3]),
                np.hstack(panels[3:6]),
                np.hstack(panels[6:9]),
            ]
        )
        header = np.zeros(
            (HEADER_HEIGHT, grid.shape[1], 3), dtype=np.uint8
        )
        cv2.putText(
            header,
            (
                f"SCARED d{dataset}k{keyframe} | frame {index:02d}/19 | "
                f"adaptation seed {args.seed}"
            ),
            (18, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.82,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        frames.append(np.vstack([header, grid]))
    return frames


def main():
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.preview.parent.mkdir(parents=True, exist_ok=True)
    all_frames = []
    for dataset in (8, 9):
        for keyframe in range(4):
            all_frames.extend(render_clip(args, dataset, keyframe))

    height, width = all_frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(args.output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not initialize the MP4 writer")
    for frame in all_frames:
        writer.write(frame)
    writer.release()
    cv2.imwrite(str(args.preview), all_frames[10])
    print(
        f"Wrote {len(all_frames)} frames at {width}x{height} "
        f"to {args.output}"
    )


if __name__ == "__main__":
    main()
