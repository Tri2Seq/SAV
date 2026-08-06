"""Pilot a source-trained RGB-only reliability gate for geometry revision."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from geometry_confidence_filter import photometric_cost


FEATURE_NAMES = (
    "p95_disparity",
    "revision_coverage",
    "mean_revision",
    "p90_revision",
    "mean_candidate_delta",
    "current_photo",
    "revised_photo",
    "photo_gain",
    "photo_win_fraction",
    "image_gradient",
    "low_texture_fraction",
    "specular_fraction",
    "temporal_disparity_change",
    "klt_matches",
    "klt_inlier_fraction",
    "klt_reprojection",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    extract = subparsers.add_parser("extract")
    extract.add_argument("--data_root", type=Path, required=True)
    extract.add_argument("--base_root", type=Path, required=True)
    extract.add_argument("--candidate_root", type=Path, required=True)
    extract.add_argument("--filtered_root", type=Path, required=True)
    extract.add_argument("--final_root", type=Path, required=True)
    extract.add_argument("--clips", nargs="+", required=True)
    extract.add_argument("--output", type=Path, required=True)
    rebase = subparsers.add_parser("rebase")
    rebase.add_argument("--features", type=Path, required=True)
    rebase.add_argument("--data_root", type=Path, required=True)
    rebase.add_argument("--prediction_root", type=Path, required=True)
    rebase.add_argument("--final_root", type=Path)
    rebase.add_argument("--output", type=Path, required=True)
    select = subparsers.add_parser("select")
    select.add_argument("--source", type=Path, required=True)
    select.add_argument("--validation", type=Path, required=True)
    select.add_argument("--model", type=Path, required=True)
    select.add_argument("--output", type=Path, required=True)
    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--features", type=Path, required=True)
    evaluate.add_argument("--model", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def prediction(path: Path) -> np.ndarray:
    return np.load(path).astype(np.float32).squeeze()


def small_disparity(values: np.ndarray, size=(320, 256)) -> np.ndarray:
    resized = cv2.resize(values, size, interpolation=cv2.INTER_LINEAR)
    return resized * size[0] / values.shape[1]


def frame_metrics(values: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    valid = (target > 0) & np.isfinite(values) & (values > 0)
    error = np.abs(values[valid] - target[valid])
    return float(error.mean()), float((error > 2).mean() * 100.0)


def diagnostics(candidate_dir: Path) -> list[dict]:
    metadata = json.loads((candidate_dir / "uncalibrated_pose_memory.json").read_text())
    pose = np.load(metadata["pose_file"])
    return json.loads(str(pose["diagnostics"]))


def extract(args: argparse.Namespace) -> None:
    rows, clips, datasets, frame_indices = [], [], [], []
    base_metrics, final_metrics = [], []
    for clip in args.clips:
        dataset, keyframe = int(clip[1]), int(clip[3:])
        data = args.data_root / f"dataset_{dataset}" / f"keyframe_{keyframe}" / "data"
        left_paths = sorted((data / "left_rectified").glob("*.png"))[:20]
        right_paths = sorted((data / "right_rectified").glob("*.png"))[:20]
        gt_paths = sorted((data / "disparity").glob("*.png"))[:20]
        pose_rows = diagnostics(args.candidate_root / clip)
        previous = None
        for index, (left_path, right_path, gt_path) in enumerate(
            zip(left_paths, right_paths, gt_paths)
        ):
            name = f"disparity_{index:05d}.npy"
            base_native = prediction(args.base_root / clip / name)
            final_native = prediction(args.final_root / clip / name)
            candidate = small_disparity(prediction(args.candidate_root / clip / name))
            base = small_disparity(base_native)
            revised = small_disparity(prediction(args.filtered_root / clip / name))
            left = cv2.resize(cv2.imread(str(left_path), cv2.IMREAD_GRAYSCALE), (320, 256))
            right = cv2.resize(cv2.imread(str(right_path), cv2.IMREAD_GRAYSCALE), (320, 256))
            current_photo = photometric_cost(left, right, base)
            revised_photo = photometric_cost(left, right, revised)
            revision = np.abs(revised - base)
            delta = np.abs(candidate - base)
            gradient = np.hypot(
                cv2.Sobel(left, cv2.CV_32F, 1, 0, ksize=3),
                cv2.Sobel(left, cv2.CV_32F, 0, 1, ksize=3),
            ) / 1020.0
            temporal = 0.0 if previous is None else float(np.mean(np.abs(base - previous)))
            pose = pose_rows[max(index - 1, 0)] if pose_rows else {}
            matches = float(pose.get("matches", 0.0)) if index else 0.0
            inliers = float(pose.get("inliers", 0.0)) if index else 0.0
            reprojection = float(pose.get("median_reprojection_px", 0.0)) if index else 0.0
            rows.append(
                (
                    np.percentile(base, 95),
                    np.mean(revision > 1e-5),
                    revision.mean(),
                    np.percentile(revision, 90),
                    delta.mean(),
                    current_photo.mean(),
                    revised_photo.mean(),
                    (current_photo - revised_photo).mean(),
                    np.mean(revised_photo + 0.005 < current_photo),
                    gradient.mean(),
                    np.mean(gradient < 0.02),
                    np.mean(left > 245),
                    temporal,
                    matches,
                    inliers / max(matches, 1.0),
                    reprojection,
                )
            )
            target = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 128.0
            base_metrics.append(frame_metrics(base_native, target))
            final_metrics.append(frame_metrics(final_native, target))
            clips.append(clip)
            datasets.append(dataset)
            frame_indices.append(index)
            previous = base
        print(f"extracted {clip}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        features=np.asarray(rows, dtype=np.float32),
        feature_names=np.asarray(FEATURE_NAMES),
        clips=np.asarray(clips),
        datasets=np.asarray(datasets),
        frame_indices=np.asarray(frame_indices),
        base_metrics=np.asarray(base_metrics),
        final_metrics=np.asarray(final_metrics),
    )


def rebase(args: argparse.Namespace) -> None:
    data = np.load(args.features)
    metrics = []
    extra = []
    previous = {}
    for clip, index in zip(data["clips"], data["frame_indices"]):
        dataset, keyframe = int(clip[1]), int(clip[3:])
        target_path = (
            args.data_root
            / f"dataset_{dataset}"
            / f"keyframe_{keyframe}"
            / "data/disparity"
        )
        target = cv2.imread(
            str(sorted(target_path.glob("*.png"))[int(index)]), cv2.IMREAD_UNCHANGED
        ).astype(np.float32) / 128.0
        values = prediction(
            args.prediction_root / str(clip) / f"disparity_{int(index):05d}.npy"
        )
        metrics.append(frame_metrics(values, target))
        if args.final_root is not None:
            final = prediction(
                args.final_root / str(clip) / f"disparity_{int(index):05d}.npy"
            )
            gate, geometry = small_disparity(values), small_disparity(final)
            data_dir = target_path.parent
            left = cv2.resize(
                cv2.imread(str(sorted((data_dir / "left_rectified").glob("*.png"))[int(index)]), cv2.IMREAD_GRAYSCALE),
                (320, 256),
            )
            right = cv2.resize(
                cv2.imread(str(sorted((data_dir / "right_rectified").glob("*.png"))[int(index)]), cv2.IMREAD_GRAYSCALE),
                (320, 256),
            )
            gate_photo = photometric_cost(left, right, gate)
            geometry_photo = photometric_cost(left, right, geometry)
            disagreement = np.abs(gate - geometry)
            gate_temporal = 0.0 if str(clip) not in previous else np.mean(np.abs(gate - previous[str(clip)][0]))
            geometry_temporal = 0.0 if str(clip) not in previous else np.mean(np.abs(geometry - previous[str(clip)][1]))
            extra.append(
                (
                    np.percentile(gate, 95),
                    disagreement.mean(),
                    np.percentile(disagreement, 90),
                    gate_photo.mean(),
                    geometry_photo.mean(),
                    (gate_photo - geometry_photo).mean(),
                    np.mean(geometry_photo + 0.005 < gate_photo),
                    gate_temporal,
                    geometry_temporal,
                )
            )
            previous[str(clip)] = (gate, geometry)
    payload = {name: data[name] for name in data.files}
    payload["base_metrics"] = np.asarray(metrics)
    if extra:
        payload["features"] = np.concatenate((data["features"], np.asarray(extra)), axis=1)
        payload["feature_names"] = np.concatenate(
            (
                data["feature_names"],
                np.asarray(
                    (
                        "gate_p95_disparity",
                        "gate_geometry_disagreement",
                        "gate_geometry_p90_disagreement",
                        "gate_photo",
                        "geometry_photo",
                        "gate_minus_geometry_photo",
                        "geometry_photo_win_fraction",
                        "gate_temporal_change",
                        "geometry_temporal_change",
                    )
                ),
            )
        )
    np.savez_compressed(args.output, **payload)


def macro_metrics(values: np.ndarray, clips: np.ndarray) -> list[float]:
    return np.mean([values[clips == clip].mean(0) for clip in np.unique(clips)], 0).tolist()


def route_metrics(data, select: np.ndarray) -> list[float]:
    values = np.where(select[:, None], data["final_metrics"], data["base_metrics"])
    return macro_metrics(values, data["clips"])


def fit_model(features, labels, c):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c, max_iter=1000, random_state=0, class_weight="balanced"),
    ).fit(features, labels)


def select(args: argparse.Namespace) -> None:
    source = np.load(args.source)
    validation = np.load(args.validation)
    labels = source["final_metrics"][:, 0] < source["base_metrics"][:, 0]
    configurations = []
    for c in (0.1, 1.0, 10.0):
        probabilities = np.zeros(len(labels), dtype=np.float32)
        for dataset in np.unique(source["datasets"]):
            train = source["datasets"] != dataset
            model = fit_model(source["features"][train], labels[train], c)
            probabilities[~train] = model.predict_proba(source["features"][~train])[:, 1]
        for threshold in (0.3, 0.5, 0.7):
            metrics = route_metrics(source, probabilities >= threshold)
            configurations.append((metrics[0], c, threshold, metrics))
    _, c, threshold, source_metrics = min(configurations)
    model = fit_model(source["features"], labels, c)
    validation_probability = model.predict_proba(validation["features"])[:, 1]
    result = {
        "protocol": "d1-d5 grouped LODO selection; d6-d7 validation",
        "features": list(FEATURE_NAMES),
        "C": c,
        "threshold": threshold,
        "source_lodo": {
            "base": macro_metrics(source["base_metrics"], source["clips"]),
            "final": macro_metrics(source["final_metrics"], source["clips"]),
            "route": source_metrics,
        },
        "validation": {
            "base": macro_metrics(validation["base_metrics"], validation["clips"]),
            "final": macro_metrics(validation["final_metrics"], validation["clips"]),
            "route": route_metrics(validation, validation_probability >= threshold),
            "selected_fraction": float(np.mean(validation_probability >= threshold)),
        },
    }
    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold}, args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def evaluate(args: argparse.Namespace) -> None:
    data = np.load(args.features)
    saved = joblib.load(args.model)
    probability = saved["model"].predict_proba(data["features"])[:, 1]
    result = {
        "base": macro_metrics(data["base_metrics"], data["clips"]),
        "final": macro_metrics(data["final_metrics"], data["clips"]),
        "route": route_metrics(data, probability >= saved["threshold"]),
        "selected_fraction": float(np.mean(probability >= saved["threshold"])),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main() -> None:
    args = parse_args()
    if args.command == "extract":
        extract(args)
    elif args.command == "rebase":
        rebase(args)
    elif args.command == "select":
        select(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
