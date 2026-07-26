"""Compare stereo errors against L/R radiometric discrepancy on shared pixels.

This is a diagnostic, not a causal test: SCARED correspondence errors could
simultaneously inflate the measured radiometric discrepancy and model EPE.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from evaluate_video_prior import numeric_key
from probe_lr_error_link import lr_discrepancy


DISPARITY_SCALE = 128.0
EDGES = [0.0, 0.05, 0.10, 0.20, 0.35, 0.60, 1.0, 10.0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scared_root", type=Path, required=True)
    parser.add_argument("--datasets", type=int, nargs="+", default=[8, 9])
    parser.add_argument("--keyframes", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--gamma", type=float, default=2.2)
    parser.add_argument(
        "--model",
        nargs=4,
        action="append",
        metavar=("NAME", "ROOT", "GLOB", "SCALE"),
        required=True,
        help="Prediction layout: ROOT/dataset_N/keyframe_K/GLOB.",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_prediction(path: Path, scale: float, shape: tuple[int, int]) -> np.ndarray:
    if path.suffix == ".npy":
        prediction = np.load(path).astype(np.float32).squeeze()
    else:
        prediction = np.asarray(Image.open(path)).astype(np.float32).squeeze()
    prediction /= scale
    if prediction.shape != shape:
        old_width = prediction.shape[1]
        prediction = cv2.resize(
            prediction, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR
        )
        prediction *= shape[1] / old_width
    return prediction


def empty_bin() -> dict[str, float | int]:
    return {"n": 0, "abs_error": 0.0, "bad2": 0}


def add_to_bin(
    accumulator: dict[str, float | int], error: np.ndarray, mask: np.ndarray
) -> None:
    count = int(mask.sum())
    accumulator["n"] += count
    accumulator["abs_error"] += float(error[mask].sum())
    accumulator["bad2"] += int((error[mask] > 2.0).sum())


def main() -> None:
    args = parse_args()
    models = {
        name: {"root": Path(root), "glob": pattern, "scale": float(scale)}
        for name, root, pattern, scale in args.model
    }
    if len(models) != len(args.model):
        raise ValueError("Model names must be unique")

    accumulators = {
        name: {
            "all": [empty_bin() for _ in range(len(EDGES) - 1)],
            "no_specular": [empty_bin() for _ in range(len(EDGES) - 1)],
        }
        for name in models
    }
    texture = [{"n": 0, "sum": 0.0} for _ in range(len(EDGES) - 1)]
    frames = 0

    for dataset_id in args.datasets:
        for keyframe_id in args.keyframes:
            keyframe_dir = (
                args.scared_root
                / f"dataset_{dataset_id}"
                / f"keyframe_{keyframe_id}"
            )
            data_dir = keyframe_dir / "data"
            left_paths = sorted(
                (data_dir / "left_rectified").glob("*.png"), key=numeric_key
            )
            right_paths = sorted(
                (data_dir / "right_rectified").glob("*.png"), key=numeric_key
            )
            gt_paths = sorted(
                (data_dir / "disparity").glob("*.png"), key=numeric_key
            )
            prediction_paths = {}
            for name, config in models.items():
                prediction_dir = (
                    config["root"]
                    / f"dataset_{dataset_id}"
                    / f"keyframe_{keyframe_id}"
                )
                prediction_paths[name] = sorted(
                    prediction_dir.glob(config["glob"]), key=numeric_key
                )

            count = min(
                args.max_frames,
                len(left_paths),
                len(right_paths),
                len(gt_paths),
                *(len(paths) for paths in prediction_paths.values()),
            )
            if count != args.max_frames:
                raise RuntimeError(
                    f"Expected {args.max_frames} frames at dataset_{dataset_id}/"
                    f"keyframe_{keyframe_id}, found {count}"
                )

            for index in range(count):
                left = cv2.imread(str(left_paths[index]), cv2.IMREAD_COLOR)
                right = cv2.imread(str(right_paths[index]), cv2.IMREAD_COLOR)
                gt = (
                    cv2.imread(str(gt_paths[index]), cv2.IMREAD_UNCHANGED)
                    .astype(np.float32)
                    / DISPARITY_SCALE
                )
                valid = gt > 0
                discrepancy, valid = lr_discrepancy(
                    left, right, gt, valid, args.gamma
                )
                predictions = {
                    name: load_prediction(
                        prediction_paths[name][index],
                        config["scale"],
                        gt.shape,
                    )
                    for name, config in models.items()
                }
                for prediction in predictions.values():
                    valid &= np.isfinite(prediction) & (prediction > 0)

                gray = left.astype(np.float32).mean(-1) / 255.0
                local_mean = cv2.blur(gray, (9, 9))
                local_square_mean = cv2.blur(gray * gray, (9, 9))
                local_texture = np.sqrt(
                    np.maximum(local_square_mean - local_mean * local_mean, 0)
                )
                value = left.max(-1).astype(np.float32) / 255.0
                saturation = (
                    (left.max(-1) - left.min(-1)).astype(np.float32)
                    / np.maximum(left.max(-1), 1)
                )
                specular = (value > 0.85) & (saturation < 0.25)

                for bin_index, (low, high) in enumerate(
                    zip(EDGES[:-1], EDGES[1:])
                ):
                    mask = valid & (discrepancy >= low) & (discrepancy < high)
                    texture[bin_index]["n"] += int(mask.sum())
                    texture[bin_index]["sum"] += float(local_texture[mask].sum())
                    for name, prediction in predictions.items():
                        error = np.abs(prediction - gt)
                        add_to_bin(
                            accumulators[name]["all"][bin_index], error, mask
                        )
                        add_to_bin(
                            accumulators[name]["no_specular"][bin_index],
                            error,
                            mask & ~specular,
                        )
                frames += 1

    rows = []
    total = sum(item["n"] for item in texture)
    for bin_index, (low, high) in enumerate(zip(EDGES[:-1], EDGES[1:])):
        row = {
            "bin": [low, high],
            "pixel_fraction": texture[bin_index]["n"] / max(total, 1),
            "mean_texture": texture[bin_index]["sum"]
            / max(texture[bin_index]["n"], 1),
            "models": {},
        }
        for name in models:
            result = {}
            for subset in ("all", "no_specular"):
                accumulator = accumulators[name][subset][bin_index]
                result[subset] = {
                    "n": accumulator["n"],
                    "epe_px": accumulator["abs_error"]
                    / max(accumulator["n"], 1),
                    "bad2_pct": 100.0
                    * accumulator["bad2"]
                    / max(accumulator["n"], 1),
                }
            row["models"][name] = result
        rows.append(row)

    output = {
        "warning": (
            "Diagnostic association only; SCARED GT correspondence error remains "
            "a possible common cause."
        ),
        "num_frames": frames,
        "shared_valid_pixels": total,
        "edges": EDGES,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
