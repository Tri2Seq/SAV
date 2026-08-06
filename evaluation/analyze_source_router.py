"""Isolate the frozen promoted/expert router on SCARED source clips."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import pearsonr, spearmanr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--promoted_root", type=Path, required=True)
    parser.add_argument("--expert_root", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def prediction_paths(root: Path, clip: str, count: int) -> list[Path]:
    paths = sorted((root / clip).glob("disparity_*.npy"))[:count]
    if len(paths) != count:
        raise RuntimeError(f"{clip}: expected {count} predictions under {root}")
    return paths


def clip_metrics(
    paths: list[Path], gt_paths: list[Path]
) -> tuple[float, list[np.ndarray]]:
    frame_epe = []
    predictions = []
    for prediction_path, gt_path in zip(paths, gt_paths):
        prediction = np.load(prediction_path).astype(np.float32).squeeze()
        target = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
        target /= 128.0
        valid = (
            (target > 0)
            & np.isfinite(prediction)
            & (prediction > 0)
        )
        frame_epe.append(float(np.abs(prediction[valid] - target[valid]).mean()))
        predictions.append(prediction)
    return float(np.mean(frame_epe)), predictions


def route_summary(
    clips: list[dict], threshold: float
) -> dict[str, float | int | list[str]]:
    selected = [row["rho95"] > threshold for row in clips]
    errors = [
        row["expert_epe_px"] if use_expert else row["promoted_epe_px"]
        for row, use_expert in zip(clips, selected)
    ]
    correct = [
        use_expert == (row["expert_epe_px"] < row["promoted_epe_px"])
        for row, use_expert in zip(clips, selected)
    ]
    oracle = np.mean(
        [
            min(row["promoted_epe_px"], row["expert_epe_px"])
            for row in clips
        ]
    )
    promoted = np.mean([row["promoted_epe_px"] for row in clips])
    macro = float(np.mean(errors))
    return {
        "threshold_rho95": float(threshold),
        "macro_epe_px": macro,
        "routing_accuracy": float(np.mean(correct)),
        "expert_routes": int(sum(selected)),
        "expert_clips": [
            row["clip"] for row, use_expert in zip(clips, selected) if use_expert
        ],
        "regret_to_oracle_epe_px": float(macro - oracle),
        "change_vs_always_promoted_epe_px": float(macro - promoted),
    }


def main() -> None:
    args = parse_args()
    clips = []
    for promoted_dir in sorted(args.promoted_root.iterdir()):
        if not promoted_dir.is_dir():
            continue
        clip = promoted_dir.name
        dataset, keyframe = clip.split("_")
        keyframe_dir = (
            args.data_root
            / f"dataset_{dataset.removeprefix('d')}"
            / f"keyframe_{keyframe.removeprefix('k')}"
        )
        gt_paths = sorted(
            (keyframe_dir / "data/disparity").glob("*.png")
        )[: args.max_frames]
        if len(gt_paths) < 5:
            continue
        count = min(args.max_frames, len(gt_paths))
        promoted_epe, promoted = clip_metrics(
            prediction_paths(args.promoted_root, clip, count), gt_paths[:count]
        )
        expert_epe, _ = clip_metrics(
            prediction_paths(args.expert_root, clip, count), gt_paths[:count]
        )
        native_width = int(promoted[0].shape[1])
        valid_prediction = np.concatenate(
            [
                prediction[np.isfinite(prediction) & (prediction > 0)]
                for prediction in promoted
            ]
        )
        p95 = float(np.percentile(valid_prediction, 95))
        clips.append(
            {
                "clip": clip,
                "frames": count,
                "native_width_px": native_width,
                "promoted_prediction_p95_px": p95,
                "rho95": p95 / native_width,
                "promoted_epe_px": promoted_epe,
                "expert_epe_px": expert_epe,
                "expert_minus_promoted_epe_px": expert_epe - promoted_epe,
                "expert_benefit_epe_px": promoted_epe - expert_epe,
            }
        )

    rho = np.asarray([row["rho95"] for row in clips])
    delta = np.asarray([row["expert_minus_promoted_epe_px"] for row in clips])
    candidate_thresholds = np.r_[
        np.nextafter(rho.min(), -np.inf),
        (np.sort(np.unique(rho))[:-1] + np.sort(np.unique(rho))[1:]) / 2,
        np.nextafter(rho.max(), np.inf),
    ]
    candidates = [route_summary(clips, float(value)) for value in candidate_thresholds]
    source_optimal = min(
        candidates,
        key=lambda row: (
            row["macro_epe_px"],
            abs(row["threshold_rho95"] - 0.15),
        ),
    )
    frozen = route_summary(clips, 0.15)
    promoted_macro = float(np.mean([row["promoted_epe_px"] for row in clips]))
    expert_macro = float(np.mean([row["expert_epe_px"] for row in clips]))
    oracle_macro = float(
        np.mean(
            [
                min(row["promoted_epe_px"], row["expert_epe_px"])
                for row in clips
            ]
        )
    )
    output = {
        "protocol": {
            "status": "source_in_sample_mechanism_evidence",
            "warning": (
                "The expert was trained on SCARED datasets1-7; this is not "
                "untouched validation or external generalization evidence."
            ),
            "clips": len(clips),
            "frames_per_clip": args.max_frames,
            "branches": {
                "promoted": "height512, iterations20",
                "expert": "height224, iterations2",
            },
            "excluded_components": ["BiDAStabilizer", "LightGlue"],
            "router_is_prediction_only": True,
            "frozen_threshold": {
                "raw_px_for_scared_width1280": 192.0,
                "rho95": 0.15,
                "rule": "expert if rho95 > 0.15",
            },
            "normalization": {
                "definition": "rho95 = promoted_prediction_p95 / native_width",
                "geometry": "d/W = (fx/W) * B/Z",
                "note": (
                    "All evaluated SCARED clips have the same width, so raw "
                    "p95 and rho95 have identical rankings."
                ),
            },
        },
        "association": {
            "target": "expert_minus_promoted_epe_px; negative means expert helps",
            "pearson_r": float(pearsonr(rho, delta).statistic),
            "pearson_p": float(pearsonr(rho, delta).pvalue),
            "spearman_rho": float(spearmanr(rho, delta).statistic),
            "spearman_p": float(spearmanr(rho, delta).pvalue),
        },
        "baselines": {
            "always_promoted_macro_epe_px": promoted_macro,
            "always_expert_macro_epe_px": expert_macro,
            "random_50_50_expected_macro_epe_px": (promoted_macro + expert_macro) / 2,
            "random_50_50_expected_routing_accuracy": 0.5,
            "oracle_macro_epe_px": oracle_macro,
        },
        "frozen_threshold_routing": frozen,
        "source_optimal_threshold_exploratory": {
            **source_optimal,
            "equivalent_threshold_px_at_width1280": (
                source_optimal["threshold_rho95"] * 1280
            ),
            "warning": "Exploratory source-fit threshold; not used to change target routing.",
        },
        "per_clip": clips,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
