"""Learn and apply a small RGB-only confidence model for geometry updates."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    train = subparsers.add_parser("train")
    train.add_argument("--example", action="append", required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--samples_per_frame", type=int, default=10000)
    train.add_argument("--max_frames", type=int, default=20)
    apply = subparsers.add_parser("apply")
    apply.add_argument("--keyframe_dir", type=Path, required=True)
    apply.add_argument("--prediction_dir", type=Path, required=True)
    apply.add_argument("--candidate_dir", type=Path, required=True)
    apply.add_argument("--model", type=Path, required=True)
    apply.add_argument("--output_dir", type=Path, required=True)
    apply.add_argument("--blend", type=float, default=0.8)
    apply.add_argument("--threshold", type=float, default=0.5)
    apply.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def load_gray(path: Path, shape: tuple[int, int]) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise IOError(f"Could not read {path}")
    return cv2.resize(image, shape[::-1], interpolation=cv2.INTER_AREA)


def photometric_cost(left: np.ndarray, right: np.ndarray, disparity: np.ndarray) -> np.ndarray:
    height, width = disparity.shape
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    warped = cv2.remap(
        right, xx - disparity.astype(np.float32), yy,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    residual = np.abs(left.astype(np.float32) - warped.astype(np.float32)) / 255.0
    return cv2.boxFilter(residual, -1, (5, 5), normalize=True)


def features(
    left: np.ndarray,
    right: np.ndarray,
    current: np.ndarray,
    candidate: np.ndarray,
) -> np.ndarray:
    delta = candidate - current
    current_cost = photometric_cost(left, right, current)
    candidate_cost = photometric_cost(left, right, candidate)
    image_gradient = np.hypot(
        cv2.Sobel(left, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(left, cv2.CV_32F, 0, 1, ksize=3),
    ) / 1020.0
    disparity_gradient = np.hypot(
        cv2.Sobel(current, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(current, cv2.CV_32F, 0, 1, ksize=3),
    )
    return np.stack(
        (
            np.abs(delta),
            delta,
            np.abs(delta) / np.maximum(current, 1.0),
            current_cost,
            candidate_cost,
            current_cost - candidate_cost,
            image_gradient,
            disparity_gradient,
            left.astype(np.float32) / 255.0,
        ),
        axis=-1,
    )


def paths(keyframe_dir: Path, limit: int) -> tuple[list[Path], list[Path], list[Path]]:
    data = keyframe_dir / "data"
    return (
        sorted((data / "left_rectified").glob("*.png"))[:limit],
        sorted((data / "right_rectified").glob("*.png"))[:limit],
        sorted((data / "disparity").glob("*.png"))[:limit],
    )


def train(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(0)
    all_features, all_labels = [], []
    for specification in args.example:
        keyframe_dir, prediction_dir, candidate_dir = map(Path, specification.split(","))
        left_paths, right_paths, gt_paths = paths(keyframe_dir, args.max_frames)
        for index, (left_path, right_path, gt_path) in enumerate(
            zip(left_paths, right_paths, gt_paths)
        ):
            current = np.load(prediction_dir / f"disparity_{index:05d}.npy").squeeze()
            candidate = np.load(candidate_dir / f"disparity_{index:05d}.npy").squeeze()
            shape = current.shape
            left, right = load_gray(left_path, shape), load_gray(right_path, shape)
            gt_native = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 128.0
            gt = cv2.resize(gt_native, shape[::-1], interpolation=cv2.INTER_LINEAR)
            gt *= shape[1] / gt_native.shape[1]
            valid = (gt > 0) & np.isfinite(current) & np.isfinite(candidate)
            indices = np.flatnonzero(valid)
            if len(indices) > args.samples_per_frame:
                indices = rng.choice(indices, args.samples_per_frame, replace=False)
            frame_features = features(left, right, current, candidate).reshape(-1, 9)
            label = np.abs(candidate - gt) < np.abs(current - gt)
            all_features.append(frame_features[indices])
            all_labels.append(label.reshape(-1)[indices])
    x, y = np.concatenate(all_features), np.concatenate(all_labels)
    mean, scale = x.mean(0), x.std(0).clip(1e-6)
    classifier = LogisticRegression(
        C=1.0, class_weight="balanced", max_iter=500, random_state=0
    ).fit((x - mean) / scale, y)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        mean=mean,
        scale=scale,
        coefficient=classifier.coef_[0],
        intercept=classifier.intercept_[0],
        positive_fraction=y.mean(),
        train_accuracy=classifier.score((x - mean) / scale, y),
        input_contract=np.asarray("rectified stereo RGB and model disparities only at inference"),
    )
    print(f"samples={len(y)} positive={y.mean():.4f} accuracy={classifier.score((x-mean)/scale, y):.4f}")


def apply(args: argparse.Namespace) -> None:
    model = np.load(args.model)
    left_paths, right_paths, _ = paths(args.keyframe_dir, args.max_frames)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    coverages = []
    for index, (left_path, right_path) in enumerate(zip(left_paths, right_paths)):
        current = np.load(args.prediction_dir / f"disparity_{index:05d}.npy").squeeze()
        candidate = np.load(args.candidate_dir / f"disparity_{index:05d}.npy").squeeze()
        left = load_gray(left_path, current.shape)
        right = load_gray(right_path, current.shape)
        x = features(left, right, current, candidate)
        logits = ((x - model["mean"]) / model["scale"]) @ model["coefficient"] + model["intercept"]
        probability = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        weight = args.blend * np.where(probability >= args.threshold, probability, 0.0)
        output = current + weight * (candidate - current)
        np.save(args.output_dir / f"disparity_{index:05d}.npy", output.astype(np.float32))
        coverages.append(float((weight > 0).mean()))
    print(f"mean_coverage={np.mean(coverages):.4f}")


def main() -> None:
    args = parse_args()
    train(args) if args.command == "train" else apply(args)


if __name__ == "__main__":
    main()
