"""Transport only DEFOM's spatial high-frequency correction into SAV."""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TRAIN = (
    "d1_k1 d1_k2 d1_k3 d2_k1 d2_k2 d2_k3 d2_k4 "
    "d3_k1 d3_k2 d3_k4 d4_k1 d4_k2 d4_k4 "
    "d5_k2 d5_k3 d5_k4"
).split()
VAL = "d3_k3 d4_k3 d5_k1".split()
CONFIRM = "d6_k1 d6_k2 d6_k3 d6_k4 d7_k1 d7_k2 d7_k3 d7_k4".split()
TEST = "d8_k0 d8_k1 d8_k2 d8_k3 d9_k0 d9_k1 d9_k2 d9_k3".split()
SIGMA = 2.0


def numeric_key(path: Path) -> int:
    return int(re.findall(r"\d+", path.stem)[-1])


def clip_data(clip: str, split: str):
    cache_split = (
        "val" if split == "val" else ("train" if split == "confirm" else split)
    )
    cache = np.load(
        ROOT / "predictions/temporal_gate_cache" / cache_split / f"{clip}.npz"
    )
    primary = cache["primary"].astype(np.float32)
    target = cache["ground_truth"].astype(np.float32)
    valid = cache["valid"].astype(bool)
    defom_split = "val" if split == "val" else (
        "test" if split == "test" else "train"
    )
    directory = ROOT / f"predictions/defom_middlebury_{defom_split}" / clip
    paths = sorted(directory.glob("disparity_*.npy"), key=numeric_key)
    if len(paths) < len(primary):
        raise RuntimeError(f"Missing DEFOM predictions in {directory}")
    secondary = []
    for path in paths[: len(primary)]:
        disparity = np.load(path).astype(np.float32).squeeze()
        scale = primary.shape[2] / disparity.shape[1]
        secondary.append(
            cv2.resize(
                disparity,
                (primary.shape[2], primary.shape[1]),
                interpolation=cv2.INTER_LINEAR,
            )
            * scale
        )
    correction = np.stack(secondary) - primary
    low_frequency = np.stack(
        [
            cv2.GaussianBlur(
                frame, (0, 0), sigmaX=SIGMA, sigmaY=SIGMA
            )
            for frame in correction
        ]
    )
    high_frequency = correction - low_frequency
    return primary, high_frequency, target, valid


def fit_coefficient():
    numerator = 0.0
    denominator = 0.0
    for clip in TRAIN:
        primary, detail, target, valid = clip_data(clip, "train")
        residual = target - primary
        numerator += float(np.sum(detail[valid] * residual[valid]))
        denominator += float(np.sum(detail[valid] ** 2))
    return float(np.clip(numerator / max(denominator, 1e-12), -2.0, 2.0))


def metrics(prediction, target, valid):
    error = np.abs(prediction[valid] - target[valid])
    temporal = []
    for time in range(1, len(prediction)):
        mask = valid[time] & valid[time - 1]
        pred_delta = prediction[time][mask] - prediction[time - 1][mask]
        gt_delta = target[time][mask] - target[time - 1][mask]
        temporal.append(float(np.mean(np.abs(pred_delta - gt_delta))))
    return {
        "epe": float(error.mean()),
        "bad2": float(np.mean(error > 2) * 100),
        "disparity_dtce": float(np.mean(temporal)),
    }


def evaluate(clips, split, coefficient):
    rows = {}
    for clip in clips:
        primary, detail, target, valid = clip_data(clip, split)
        prediction = primary + coefficient * detail
        rows[clip] = {
            "sav": metrics(primary, target, valid),
            "detail_transport": metrics(prediction, target, valid),
        }
    macro = {
        method: {
            metric: float(np.mean([rows[c][method][metric] for c in clips]))
            for metric in ("epe", "bad2", "disparity_dtce")
        }
        for method in ("sav", "detail_transport")
    }
    return rows, macro


def main() -> None:
    coefficient = fit_coefficient()
    output = {
        "sigma": SIGMA,
        "coefficient": coefficient,
        "fit": "closed-form L2 on d1--5 training clips",
    }
    for name, clips in (
        ("validation", VAL),
        ("confirmation", CONFIRM),
        ("test", TEST),
    ):
        rows, macro = evaluate(
            clips, "val" if name == "validation" else (
                "confirm" if name == "confirmation" else "test"
            ), coefficient
        )
        output[name] = rows
        output[f"{name}_macro"] = macro
    path = ROOT / "predictions/spatial_detail_transport.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
