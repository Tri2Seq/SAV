"""GT-free LightGlue calibration of an existing SCARED disparity video."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.linear_model import HuberRegressor, LinearRegression, RANSACRegressor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--disparity_dir", type=Path, required=True)
    parser.add_argument("--lightglue_root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--max_keypoints", type=int, default=4096)
    parser.add_argument(
        "--dy_thresholds", type=float, nargs="+", default=[0.5, 1.0, 2.0]
    )
    parser.add_argument(
        "--score_thresholds",
        type=float,
        nargs="+",
        default=[0.05, 0.1, 0.2, 0.3],
    )
    parser.add_argument("--ransac_threshold", type=float, default=2.0)
    parser.add_argument("--min_matches", type=int, default=12)
    return parser.parse_args()


def load_image(path: Path) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Could not read {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return (
        torch.from_numpy(np.ascontiguousarray(image))
        .permute(2, 0, 1)
        .float()
        .div_(255.0)
        .cuda()
    )


def sample_disparity(disparity: np.ndarray, points: np.ndarray) -> np.ndarray:
    return cv2.remap(
        disparity,
        points[:, 0].astype(np.float32),
        points[:, 1].astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=np.nan,
    ).reshape(-1)


def robust_fit(
    source: np.ndarray,
    target: np.ndarray,
    scores: np.ndarray,
    fit_intercept: bool,
    residual_threshold: float,
    refit: str = "huber",
) -> tuple[tuple[float, float, int], dict[str, float | int]]:
    x = source[:, None]
    ransac = RANSACRegressor(
        estimator=LinearRegression(fit_intercept=fit_intercept),
        min_samples=2 if fit_intercept else 1,
        residual_threshold=residual_threshold,
        max_trials=200,
        random_state=0,
    ).fit(x, target)
    inliers = ransac.inlier_mask_
    if inliers.sum() < (3 if fit_intercept else 2):
        inliers = np.ones(len(source), dtype=bool)
    if refit == "huber":
        estimator = HuberRegressor(
            fit_intercept=fit_intercept,
            epsilon=1.35,
            alpha=0.0,
            max_iter=200,
        ).fit(x[inliers], target[inliers], sample_weight=scores[inliers])
    elif refit == "ransac":
        estimator = ransac.estimator_
    else:
        raise ValueError(f"Unknown refit method: {refit}")
    scale = float(estimator.coef_[0])
    offset = float(estimator.intercept_) if fit_intercept else 0.0
    residual = np.abs(scale * source + offset - target)
    diagnostics = {
        "matches": int(len(source)),
        "inliers": int(inliers.sum()),
        "inlier_ratio": float(inliers.mean()),
        "median_abs_residual_px": float(np.median(residual)),
        "mean_abs_residual_px": float(np.mean(residual)),
        "p90_abs_residual_px": float(np.percentile(residual, 90)),
    }
    return (scale, offset, int(inliers.sum())), diagnostics


def temporal_median(
    parameters: list[tuple[float, float, int]], window: int = 5
) -> list[tuple[float, float, int]]:
    radius = window // 2
    smoothed = []
    for index, (_, _, inliers) in enumerate(parameters):
        neighbors = parameters[
            max(0, index - radius) : min(len(parameters), index + radius + 1)
        ]
        smoothed.append(
            (
                float(np.median([item[0] for item in neighbors])),
                float(np.median([item[1] for item in neighbors])),
                inliers,
            )
        )
    return smoothed


def parameter_diagnostics(
    frame: dict[str, np.ndarray],
    parameters: tuple[float, float, int],
    residual_threshold: float,
) -> dict[str, float | int]:
    scale, offset, _ = parameters
    residual = np.abs(scale * frame["sav"] + offset - frame["sparse"])
    inliers = residual <= residual_threshold
    return {
        "matches": int(len(residual)),
        "inliers": int(inliers.sum()),
        "inlier_ratio": float(inliers.mean()),
        "median_abs_residual_px": float(np.median(residual)),
        "mean_abs_residual_px": float(np.mean(residual)),
        "p90_abs_residual_px": float(np.percentile(residual, 90)),
    }


def surface_features(
    disparity: np.ndarray,
    x_norm: np.ndarray,
    y_norm: np.ndarray,
    quadratic: bool,
) -> np.ndarray:
    features = [
        disparity,
        np.ones_like(disparity),
        x_norm,
        y_norm,
    ]
    if quadratic:
        features.extend([x_norm**2, y_norm**2, x_norm * y_norm])
    return np.stack(features, axis=1)


def robust_surface_fit(
    frame: dict[str, np.ndarray],
    quadratic: bool,
    residual_threshold: float,
) -> tuple[tuple[list[float], int], dict[str, float | int]]:
    features = surface_features(
        frame["sav"], frame["x_norm"], frame["y_norm"], quadratic
    )
    ransac = RANSACRegressor(
        estimator=LinearRegression(fit_intercept=False),
        min_samples=features.shape[1],
        residual_threshold=residual_threshold,
        max_trials=200,
        random_state=0,
    ).fit(features, frame["sparse"])
    inliers = ransac.inlier_mask_
    huber = HuberRegressor(
        fit_intercept=False,
        epsilon=1.35,
        alpha=0.0,
        max_iter=500,
    ).fit(
        features[inliers],
        frame["sparse"][inliers],
        sample_weight=frame["score"][inliers],
    )
    coefficients = huber.coef_.astype(float)
    residual = np.abs(features @ coefficients - frame["sparse"])
    diagnostics = {
        "matches": int(len(residual)),
        "inliers": int(inliers.sum()),
        "inlier_ratio": float(inliers.mean()),
        "median_abs_residual_px": float(np.median(residual)),
        "mean_abs_residual_px": float(np.mean(residual)),
        "p90_abs_residual_px": float(np.percentile(residual, 90)),
    }
    return (coefficients.tolist(), int(inliers.sum())), diagnostics


def fit_residual_grid(
    frame: dict[str, np.ndarray],
    affine: tuple[float, float, int],
    residual_threshold: float,
    grid_size: int = 4,
) -> tuple[np.ndarray, dict[str, float | int]]:
    scale, offset, _ = affine
    signed_residual = frame["sparse"] - (scale * frame["sav"] + offset)
    inliers = np.abs(signed_residual) <= residual_threshold
    x_bin = np.clip(
        ((frame["x_norm"] + 1.0) * 0.5 * grid_size).astype(int),
        0,
        grid_size - 1,
    )
    y_bin = np.clip(
        ((frame["y_norm"] + 1.0) * 0.5 * grid_size).astype(int),
        0,
        grid_size - 1,
    )
    grid = np.zeros((grid_size, grid_size), dtype=np.float32)
    for row in range(grid_size):
        for column in range(grid_size):
            keep = inliers & (x_bin == column) & (y_bin == row)
            if keep.any():
                grid[row, column] = np.median(signed_residual[keep])
    sampled = grid[y_bin, x_bin]
    residual = np.abs(
        scale * frame["sav"] + offset + sampled - frame["sparse"]
    )
    diagnostics = {
        "matches": int(len(residual)),
        "inliers": int(inliers.sum()),
        "inlier_ratio": float(inliers.mean()),
        "median_abs_residual_px": float(np.median(residual)),
        "mean_abs_residual_px": float(np.mean(residual)),
        "p90_abs_residual_px": float(np.percentile(residual, 90)),
        "grid_min_px": float(grid.min()),
        "grid_max_px": float(grid.max()),
        "grid_rms_px": float(np.sqrt(np.mean(grid**2))),
    }
    return grid, diagnostics


def dense_residual_grid(grid: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    dense = cv2.resize(grid, (width, height), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(
        dense,
        (0, 0),
        sigmaX=width / 32.0,
        sigmaY=height / 32.0,
    )


def extract_matches(
    left_paths: list[Path],
    right_paths: list[Path],
    disparity_paths: list[Path],
    extractor,
    matcher,
) -> list[dict[str, np.ndarray]]:
    from lightglue.utils import rbd

    frames = []
    with torch.inference_mode():
        for index, (left_path, right_path, disparity_path) in enumerate(
            zip(left_paths, right_paths, disparity_paths)
        ):
            left = load_image(left_path)
            right = load_image(right_path)
            features0 = extractor.extract(left, resize=None)
            features1 = extractor.extract(right, resize=None)
            matched = matcher({"image0": features0, "image1": features1})
            features0, features1, matched = [
                rbd(value) for value in (features0, features1, matched)
            ]
            indices = matched["matches"]
            points0 = features0["keypoints"][indices[:, 0]].cpu().numpy()
            points1 = features1["keypoints"][indices[:, 1]].cpu().numpy()
            scores = matched["scores"].cpu().numpy()
            sparse_disparity = points0[:, 0] - points1[:, 0]
            dy = np.abs(points0[:, 1] - points1[:, 1])
            sav = np.load(disparity_path).squeeze().astype(np.float32)
            image_height, image_width = left.shape[-2:]
            if sav.shape != (image_height, image_width):
                disparity_scale = image_width / sav.shape[1]
                sav = cv2.resize(
                    sav,
                    (image_width, image_height),
                    interpolation=cv2.INTER_LINEAR,
                ) * disparity_scale
            sav_sparse = sample_disparity(sav, points0)
            height, width = sav.shape
            x_norm = 2.0 * points0[:, 0] / (width - 1) - 1.0
            y_norm = 2.0 * points0[:, 1] / (height - 1) - 1.0
            valid = (
                np.isfinite(sav_sparse)
                & (sav_sparse > 0)
                & (sparse_disparity > 0)
            )
            frames.append(
                {
                    "sav": sav_sparse[valid],
                    "sparse": sparse_disparity[valid],
                    "dy": dy[valid],
                    "score": scores[valid],
                    "x_norm": x_norm[valid],
                    "y_norm": y_norm[valid],
                }
            )
            print(
                f"frame={index:02d} lightglue={len(indices)} "
                f"positive={int(valid.sum())}",
                flush=True,
            )
    return frames


def fit_configurations(
    frames: list[dict[str, np.ndarray]],
    dy_thresholds: list[float],
    score_thresholds: list[float],
    ransac_threshold: float,
    min_matches: int,
) -> dict:
    configurations = {}
    for dy_threshold in dy_thresholds:
        for score_threshold in score_thresholds:
            key = f"dy{dy_threshold:g}_score{score_threshold:g}"
            selected = []
            for frame in frames:
                keep = (
                    (frame["dy"] < dy_threshold)
                    & (frame["score"] >= score_threshold)
                )
                selected.append(
                    {
                        name: frame[name][keep]
                        for name in (
                            "sav",
                            "sparse",
                            "score",
                            "x_norm",
                            "y_norm",
                        )
                    }
                )
            pooled = {
                name: np.concatenate([frame[name] for frame in selected])
                for name in (
                    "sav",
                    "sparse",
                    "score",
                    "x_norm",
                    "y_norm",
                )
            }
            if len(pooled["sav"]) < min_matches:
                continue

            clip = {}
            clip_diagnostics = {}
            for mode, intercept in (("scale", False), ("affine", True)):
                clip[mode], clip_diagnostics[mode] = robust_fit(
                    pooled["sav"],
                    pooled["sparse"],
                    pooled["score"],
                    intercept,
                    ransac_threshold,
                )
            clip["ransac_affine"], clip_diagnostics["ransac_affine"] = robust_fit(
                pooled["sav"],
                pooled["sparse"],
                pooled["score"],
                True,
                ransac_threshold,
                refit="ransac",
            )
            clip["plane"], clip_diagnostics["plane"] = robust_surface_fit(
                pooled, False, ransac_threshold
            )
            clip["quadratic"], clip_diagnostics["quadratic"] = (
                robust_surface_fit(pooled, True, ransac_threshold)
            )
            clip["residual_grid"], clip_diagnostics["residual_grid"] = (
                fit_residual_grid(pooled, clip["affine"], ransac_threshold)
            )

            per_frame = {"scale": [], "affine": []}
            frame_diagnostics = {"scale": [], "affine": []}
            for frame in selected:
                for mode, intercept in (("scale", False), ("affine", True)):
                    if len(frame["sav"]) >= min_matches:
                        params, diagnostics = robust_fit(
                            frame["sav"],
                            frame["sparse"],
                            frame["score"],
                            intercept,
                            ransac_threshold,
                        )
                    else:
                        params = clip[mode]
                        diagnostics = clip_diagnostics[mode]
                    per_frame[mode].append(params)
                    frame_diagnostics[mode].append(diagnostics)
            per_frame["affine_median"] = temporal_median(per_frame["affine"])
            frame_diagnostics["affine_median"] = [
                parameter_diagnostics(frame, params, ransac_threshold)
                for frame, params in zip(
                    selected, per_frame["affine_median"]
                )
            ]

            configurations[key] = {
                "dy_threshold": dy_threshold,
                "score_threshold": score_threshold,
                "matches_per_frame": [len(frame["sav"]) for frame in selected],
                "clip": clip,
                "frame": per_frame,
                "fit_diagnostics": {
                    "clip": clip_diagnostics,
                    "frame": frame_diagnostics,
                },
            }
    return configurations


def evaluate(
    configurations: dict,
    disparity_paths: list[Path],
    gt_paths: list[Path],
) -> tuple[float, dict]:
    predictions = [
        np.load(path).squeeze().astype(np.float32) for path in disparity_paths
    ]
    targets = [
        cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 128.0
        for path in gt_paths
    ]
    if predictions[0].shape != targets[0].shape:
        target_height, target_width = targets[0].shape
        predictions = [
            cv2.resize(
                prediction,
                (target_width, target_height),
                interpolation=cv2.INTER_LINEAR,
            )
            * (target_width / prediction.shape[1])
            for prediction in predictions
        ]

    baseline = float(
        np.mean(
            [
                np.abs(prediction[target > 0] - target[target > 0]).mean()
                for prediction, target in zip(predictions, targets)
            ]
        )
    )
    metrics = {}
    for config_name, config in configurations.items():
        metrics[config_name] = {}
        variants = {
            "clip_scale": [config["clip"]["scale"]] * len(predictions),
            "clip_affine": [config["clip"]["affine"]] * len(predictions),
            "clip_ransac_affine": [
                config["clip"]["ransac_affine"]
            ] * len(predictions),
            "frame_scale": config["frame"]["scale"],
            "frame_affine": config["frame"]["affine"],
            "frame_affine_median": config["frame"]["affine_median"],
        }
        clip_diagnostics = config["fit_diagnostics"]["clip"]["affine"]
        clip_gate = (
            clip_diagnostics["inlier_ratio"] >= 0.5
            and clip_diagnostics["median_abs_residual_px"] <= 1.0
        )
        variants["clip_affine_gated"] = (
            variants["clip_affine"]
            if clip_gate
            else [(1.0, 0.0, 0)] * len(predictions)
        )
        frame_gate = [
            diagnostic["inlier_ratio"] >= 0.5
            and diagnostic["median_abs_residual_px"] <= 1.0
            for diagnostic in config["fit_diagnostics"]["frame"][
                "affine_median"
            ]
        ]
        variants["frame_affine_median_gated"] = [
            params if passed else (1.0, 0.0, 0)
            for params, passed in zip(variants["frame_affine_median"], frame_gate)
        ]
        for variant, params in variants.items():
            frame_epe = []
            for prediction, target, (scale, offset, _) in zip(
                predictions, targets, params
            ):
                calibrated = np.maximum(scale * prediction + offset, 1e-6)
                valid = target > 0
                frame_epe.append(
                    float(np.abs(calibrated[valid] - target[valid]).mean())
                )
            metrics[config_name][variant] = {
                "epe_px": float(np.mean(frame_epe)),
                "per_frame_epe_px": frame_epe,
                "parameters": [
                    [float(scale), float(offset), int(inliers)]
                    for scale, offset, inliers in params
                ],
            }
            if variant == "clip_affine_gated":
                metrics[config_name][variant]["gate_passed"] = clip_gate
            elif variant == "frame_affine_median_gated":
                metrics[config_name][variant]["gate_passed"] = frame_gate
        height, width = predictions[0].shape
        y_norm, x_norm = np.meshgrid(
            np.linspace(-1.0, 1.0, height, dtype=np.float32),
            np.linspace(-1.0, 1.0, width, dtype=np.float32),
            indexing="ij",
        )
        for variant, quadratic in (
            ("clip_plane", False),
            ("clip_quadratic", True),
        ):
            coefficients, inliers = config["clip"][
                "quadratic" if quadratic else "plane"
            ]
            frame_epe = []
            for prediction, target in zip(predictions, targets):
                features = surface_features(
                    prediction.reshape(-1),
                    x_norm.reshape(-1),
                    y_norm.reshape(-1),
                    quadratic,
                )
                calibrated = np.maximum(
                    (features @ np.asarray(coefficients)).reshape(
                        prediction.shape
                    ),
                    1e-6,
                )
                valid = target > 0
                frame_epe.append(
                    float(np.abs(calibrated[valid] - target[valid]).mean())
                )
            metrics[config_name][variant] = {
                "epe_px": float(np.mean(frame_epe)),
                "per_frame_epe_px": frame_epe,
                "coefficients": coefficients,
                "inliers": inliers,
            }
        scale, offset, inliers = config["clip"]["affine"]
        grid = config["clip"]["residual_grid"]
        correction = dense_residual_grid(grid, predictions[0].shape)
        frame_epe = []
        for prediction, target in zip(predictions, targets):
            calibrated = np.maximum(
                scale * prediction + offset + correction, 1e-6
            )
            valid = target > 0
            frame_epe.append(
                float(np.abs(calibrated[valid] - target[valid]).mean())
            )
        metrics[config_name]["clip_affine_grid4x4"] = {
            "epe_px": float(np.mean(frame_epe)),
            "per_frame_epe_px": frame_epe,
            "parameters": [scale, offset],
            "residual_grid": grid.tolist(),
            "inliers": inliers,
        }
    return baseline, metrics


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.lightglue_root))
    from lightglue import LightGlue, SuperPoint

    data_dir = args.keyframe_dir / "data"
    left_paths = sorted((data_dir / "left_rectified").glob("*.png"))[
        : args.max_frames
    ]
    right_paths = sorted((data_dir / "right_rectified").glob("*.png"))[
        : args.max_frames
    ]
    gt_paths = sorted((data_dir / "disparity").glob("*.png"))[: args.max_frames]
    disparity_paths = sorted(args.disparity_dir.glob("disparity_*.npy"))[
        : args.max_frames
    ]
    counts = {
        "left": len(left_paths),
        "right": len(right_paths),
        "prediction": len(disparity_paths),
        "gt": len(gt_paths),
    }
    if any(count != args.max_frames for count in counts.values()):
        raise RuntimeError(f"Need {args.max_frames} frames, got {counts}")

    extractor = SuperPoint(max_num_keypoints=args.max_keypoints).eval().cuda()
    matcher = LightGlue(
        features="superpoint",
        filter_threshold=min(args.score_thresholds),
    ).eval().cuda()
    matches = extract_matches(
        left_paths, right_paths, disparity_paths, extractor, matcher
    )
    configurations = fit_configurations(
        matches,
        args.dy_thresholds,
        args.score_thresholds,
        args.ransac_threshold,
        args.min_matches,
    )
    baseline, metrics = evaluate(configurations, disparity_paths, gt_paths)
    ranked = sorted(
        (
            result["epe_px"],
            config_name,
            variant,
        )
        for config_name, variants in metrics.items()
        for variant, result in variants.items()
    )
    output = {
        "keyframe_dir": str(args.keyframe_dir),
        "disparity_dir": str(args.disparity_dir),
        "protocol": {
            "max_frames": args.max_frames,
            "max_keypoints": args.max_keypoints,
            "gt_used_for_fitting": False,
            "temporal_median_window": 5,
            "gate": {
                "min_inlier_ratio": 0.5,
                "max_median_abs_residual_px": 1.0,
            },
        },
        "baseline_epe_px": baseline,
        "best": {
            "epe_px": ranked[0][0],
            "configuration": ranked[0][1],
            "variant": ranked[0][2],
        },
        "configurations": {
            name: {
                "dy_threshold": config["dy_threshold"],
                "score_threshold": config["score_threshold"],
                "matches_per_frame": config["matches_per_frame"],
                "fit_diagnostics": config["fit_diagnostics"],
                "metrics": metrics[name],
            }
            for name, config in configurations.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output["best"], indent=2))


if __name__ == "__main__":
    main()
