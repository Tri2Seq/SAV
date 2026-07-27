"""Fit or apply a tiny causal fast/slow adaptation-residual gate."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize


FEATURE_NAMES = (
    "base_motion",
    "image_motion",
    "photometric_level",
    "photometric_change",
    "residual_innovation",
)
SCARED_DISPARITY_SCALE = 128.0


def parse_args():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True)
    fit = subparsers.add_parser("fit")
    fit.add_argument("--split_file", type=Path, required=True)
    fit.add_argument("--scared_root", type=Path, required=True)
    fit.add_argument("--base_root", type=Path, required=True)
    fit.add_argument("--adapted_root", type=Path, required=True)
    fit.add_argument("--fast_decay", type=float, default=0.5)
    fit.add_argument("--slow_decay", type=float, default=0.95)
    fit.add_argument("--max_frames", type=int, default=20)
    fit.add_argument("--l2", type=float, default=1e-2)
    fit.add_argument("--output_model", type=Path, required=True)

    apply = subparsers.add_parser("apply")
    apply.add_argument("--sequence_root", type=Path, required=True)
    apply.add_argument(
        "--image_layout", choices=("scared", "drends"), required=True
    )
    apply.add_argument("--base_dir", type=Path, required=True)
    apply.add_argument("--adapted_dir", type=Path, required=True)
    apply.add_argument("--model", type=Path, required=True)
    apply.add_argument("--max_frames", type=int, default=0)
    apply.add_argument("--output_dir", type=Path, required=True)
    return parser.parse_args()


def prediction_paths(directory, max_frames):
    paths = sorted(directory.glob("disparity_*.npy"))
    return paths[:max_frames] if max_frames else paths


def load_predictions(directory, max_frames):
    paths = prediction_paths(directory, max_frames)
    if not paths:
        raise RuntimeError(f"No disparities in {directory}")
    return paths, np.stack(
        [np.load(path).astype(np.float32).squeeze() for path in paths]
    )


def image_paths(sequence_root, layout, max_frames):
    if layout == "scared":
        image_root = sequence_root / "data"
        left = sorted((image_root / "left_rectified").glob("*.png"))
        right = sorted((image_root / "right_rectified").glob("*.png"))
    else:
        left = sorted((sequence_root / "rect_left").glob("*.png"))
        right = sorted((sequence_root / "rect_right").glob("*.png"))
    if max_frames:
        left, right = left[:max_frames], right[:max_frames]
    if not left or len(left) != len(right):
        raise RuntimeError("Left/right image sequences do not match")
    return left, right


def filtered_bank(residual, fast_decay, slow_decay):
    fast = np.empty_like(residual)
    slow = np.empty_like(residual)
    fast[0] = residual[0]
    slow[0] = residual[0]
    for index in range(1, len(residual)):
        fast[index] = (
            fast_decay * fast[index - 1]
            + (1.0 - fast_decay) * residual[index]
        )
        slow[index] = (
            slow_decay * slow[index - 1]
            + (1.0 - slow_decay) * residual[index]
        )
    return fast, slow


def robust_ratio(numerator, denominator):
    return float(
        np.median(np.abs(numerator))
        / max(float(np.median(np.abs(denominator))), 1e-3)
    )


def photometric_level(left, right, disparity):
    height, width = left.shape
    target_size = (max(width // 4, 1), max(height // 4, 1))
    left = cv2.resize(left, target_size, interpolation=cv2.INTER_AREA)
    right = cv2.resize(right, target_size, interpolation=cv2.INTER_AREA)
    old_width = disparity.shape[1]
    disparity = cv2.resize(
        disparity, target_size, interpolation=cv2.INTER_LINEAR
    )
    disparity *= target_size[0] / old_width
    grid_x, grid_y = np.meshgrid(
        np.arange(target_size[0], dtype=np.float32),
        np.arange(target_size[1], dtype=np.float32),
    )
    sample_x = grid_x - disparity
    warped = cv2.remap(
        right,
        sample_x,
        grid_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    valid = (sample_x >= 0) & (sample_x <= target_size[0] - 1)
    difference = np.abs(np.log1p(left) - np.log1p(warped))
    return float(np.median(difference[valid]))


def sequence_features(sequence_root, layout, base, residual):
    left_paths, right_paths = image_paths(sequence_root, layout, len(base))
    features = []
    previous_left = None
    previous_photo = None
    for index, (left_path, right_path) in enumerate(
        zip(left_paths, right_paths)
    ):
        left = cv2.imread(str(left_path), cv2.IMREAD_GRAYSCALE).astype(
            np.float32
        )
        right = cv2.imread(str(right_path), cv2.IMREAD_GRAYSCALE).astype(
            np.float32
        )
        photo = photometric_level(left, right, base[index])
        if index == 0:
            base_motion = image_motion = photo_change = 0.0
            residual_innovation = 0.0
        else:
            base_motion = robust_ratio(
                base[index] - base[index - 1], base[index - 1]
            )
            image_motion = robust_ratio(left - previous_left, previous_left)
            photo_change = abs(photo - previous_photo)
            residual_innovation = robust_ratio(
                residual[index] - residual[index - 1],
                residual[index - 1],
            )
        features.append(
            [
                np.log1p(base_motion),
                np.log1p(image_motion),
                photo,
                np.log1p(photo_change),
                np.log1p(residual_innovation),
            ]
        )
        previous_left = left
        previous_photo = photo
    return np.asarray(features, dtype=np.float64)


def split_keys(path):
    keys = []
    for line in path.read_text().splitlines():
        match = re.search(r"dataset(\d+)/keyframe(\d+)", line)
        if match:
            keys.append((int(match.group(1)), int(match.group(2))))
    if not keys:
        raise ValueError(f"No SCARED keys in {path}")
    return keys


def sigmoid(values):
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30, 30)))


def fit(args):
    rows = []
    targets = []
    importance = []
    oracle_rows = []
    for dataset, keyframe in split_keys(args.split_file):
        clip = f"d{dataset}_k{keyframe}"
        sequence_root = (
            args.scared_root / f"dataset_{dataset}" / f"keyframe_{keyframe}"
        )
        _, base = load_predictions(args.base_root / clip, args.max_frames)
        _, adapted = load_predictions(
            args.adapted_root / clip, args.max_frames
        )
        residual = adapted - base
        fast, slow = filtered_bank(
            residual, args.fast_decay, args.slow_decay
        )
        features = sequence_features(
            sequence_root, "scared", base, residual
        )
        gt_paths = sorted(
            (sequence_root / "data" / "disparity").glob("*.png")
        )[: len(base)]
        for index, gt_path in enumerate(gt_paths[1:], start=1):
            gt = (
                cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED).astype(
                    np.float32
                )
                / SCARED_DISPARITY_SCALE
            )
            valid = (gt > 0) & np.isfinite(gt)
            direction = fast[index] - slow[index]
            target = gt - base[index] - slow[index]
            denominator = float(np.sum(direction[valid] ** 2))
            if denominator <= 1e-8:
                continue
            oracle = float(
                np.clip(
                    np.sum(direction[valid] * target[valid]) / denominator,
                    0.0,
                    1.0,
                )
            )
            rows.append(features[index])
            targets.append(oracle)
            importance.append(denominator / max(int(valid.sum()), 1))
            oracle_rows.append(
                {"clip": clip, "frame": index, "oracle_fast_weight": oracle}
            )

    rows = np.asarray(rows)
    targets = np.asarray(targets)
    importance = np.asarray(importance)
    mean = rows.mean(axis=0)
    std = np.maximum(rows.std(axis=0), 1e-6)
    normalized = (rows - mean) / std
    design = np.column_stack([np.ones(len(rows)), normalized])
    weights = importance / max(float(importance.mean()), 1e-12)

    def objective(parameters):
        error = sigmoid(design @ parameters) - targets
        return float(
            np.mean(weights * error * error)
            + args.l2 * np.sum(parameters[1:] ** 2)
        )

    result = minimize(
        objective,
        np.zeros(design.shape[1]),
        method="L-BFGS-B",
    )
    prediction = sigmoid(design @ result.x)
    output = {
        "feature_names": FEATURE_NAMES,
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "gate_parameters": result.x.tolist(),
        "fast_decay": args.fast_decay,
        "slow_decay": args.slow_decay,
        "l2": args.l2,
        "num_training_frames": len(rows),
        "optimizer_success": bool(result.success),
        "oracle_gate_mean": float(targets.mean()),
        "predicted_gate_mean": float(prediction.mean()),
        "gate_target_rmse": float(np.sqrt(np.mean((prediction - targets) ** 2))),
        "training_rows": oracle_rows,
    }
    args.output_model.parent.mkdir(parents=True, exist_ok=True)
    args.output_model.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: value for key, value in output.items()
                      if key != "training_rows"}, indent=2))


def apply(args):
    model = json.loads(args.model.read_text())
    paths, base = load_predictions(args.base_dir, args.max_frames)
    _, adapted = load_predictions(args.adapted_dir, args.max_frames)
    if base.shape != adapted.shape:
        raise RuntimeError("Base and adapted disparities do not match")
    residual = adapted - base
    fast, slow = filtered_bank(
        residual, model["fast_decay"], model["slow_decay"]
    )
    features = sequence_features(
        args.sequence_root, args.image_layout, base, residual
    )
    normalized = (
        features - np.asarray(model["feature_mean"])
    ) / np.asarray(model["feature_std"])
    design = np.column_stack([np.ones(len(features)), normalized])
    gate = sigmoid(design @ np.asarray(model["gate_parameters"]))
    correction = (
        gate[:, None, None] * fast
        + (1.0 - gate[:, None, None]) * slow
    )
    prediction = base + correction
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path, frame in zip(paths, prediction):
        np.save(args.output_dir / path.name, frame.astype(np.float32))
    (args.output_dir / "gate.json").write_text(
        json.dumps(
            {
                "model": str(args.model),
                "fast_weight": gate.tolist(),
                "features": features.tolist(),
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"Wrote {len(prediction)} predictions; "
        f"mean fast weight={gate.mean():.4f}"
    )


def main():
    args = parse_args()
    if args.mode == "fit":
        fit(args)
    else:
        apply(args)


if __name__ == "__main__":
    main()
