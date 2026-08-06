"""Aggregate the fixed target full-core leave-one-clip-out protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


CLIPS = tuple(f"d{dataset}_k{keyframe}" for dataset in (8, 9) for keyframe in range(4))
METRICS = ("epe_px", "bad1_pct", "bad2_pct")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics_dir", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--promoted_predictions", type=Path, required=True)
    parser.add_argument("--adapted_predictions", type=Path, required=True)
    parser.add_argument(
        "--protocol",
        choices=("loco", "final_development"),
        default="loco",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_metrics(path: Path) -> dict[str, float]:
    disparity = json.loads(path.read_text())["headline"]["disparity"]
    return {metric: float(disparity[metric]) for metric in METRICS}


def macro(rows: dict[str, dict[str, float]]) -> dict[str, float]:
    return {
        metric: float(np.mean([rows[clip][metric] for clip in CLIPS]))
        for metric in METRICS
    }


def equal_ensemble_metrics(
    data_root: Path,
    promoted_root: Path,
    adapted_root: Path,
) -> dict[str, dict[str, float]]:
    per_clip = {}
    for clip in CLIPS:
        dataset, keyframe = clip.split("_")
        gt_paths = sorted(
            (
                data_root
                / f"dataset_{dataset.removeprefix('d')}"
                / f"keyframe_{keyframe.removeprefix('k')}"
                / "data/disparity"
            ).glob("*.png")
        )[:20]
        frame_rows = []
        for frame, gt_path in enumerate(gt_paths):
            target = (
                cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
                / 128.0
            )
            promoted = np.load(
                promoted_root / clip / f"disparity_{frame:05d}.npy"
            ).astype(np.float32)
            adapted = np.load(
                adapted_root / clip / f"disparity_{frame:05d}.npy"
            ).astype(np.float32)
            prediction = 0.5 * promoted + 0.5 * adapted
            valid = (
                (target > 0)
                & np.isfinite(prediction)
                & (prediction > 0)
            )
            error = np.abs(prediction[valid] - target[valid])
            frame_rows.append(
                {
                    "epe_px": float(error.mean()),
                    "bad1_pct": float((error > 1.0).mean() * 100.0),
                    "bad2_pct": float((error > 2.0).mean() * 100.0),
                }
            )
        per_clip[clip] = {
            metric: float(np.mean([row[metric] for row in frame_rows]))
            for metric in METRICS
        }
    return per_clip


def main() -> None:
    args = parse_args()
    branches = {
        branch: {
            clip: load_metrics(args.metrics_dir / f"{branch}_{clip}.json")
            for clip in CLIPS
        }
        for branch in ("adapted", "promoted", "expert")
    }
    summaries = {branch: macro(rows) for branch, rows in branches.items()}

    per_clip = {}
    all_three_wins = 0
    for clip in CLIPS:
        wins = {
            metric: branches["adapted"][clip][metric]
            < branches["promoted"][clip][metric]
            for metric in METRICS
        }
        wins["all_three"] = all(wins.values())
        all_three_wins += int(wins["all_three"])
        per_clip[clip] = {
            branch: branches[branch][clip] for branch in branches
        }
        per_clip[clip]["wins_vs_promoted"] = wins

    overall_wins = {
        metric: summaries["adapted"][metric] < summaries["promoted"][metric]
        for metric in METRICS
    }
    overall_wins["all_three"] = all(overall_wins.values())
    equal_per_clip = equal_ensemble_metrics(
        args.data_root,
        args.promoted_predictions,
        args.adapted_predictions,
    )
    equal_summary = macro(equal_per_clip)
    equal_wins = {
        metric: equal_summary[metric] < summaries["promoted"][metric]
        for metric in METRICS
    }
    equal_wins["all_three"] = all(equal_wins.values())
    equal_clip_wins = {
        clip: {
            metric: equal_per_clip[clip][metric]
            < branches["promoted"][clip][metric]
            for metric in METRICS
        }
        for clip in CLIPS
    }
    for wins in equal_clip_wins.values():
        wins["all_three"] = all(wins.values())
    equal_all_three_count = sum(
        int(wins["all_three"]) for wins in equal_clip_wins.values()
    )
    final_development = args.protocol == "final_development"
    output = {
        "protocol": {
            "status": (
                "target_train_development_same_domain"
                if final_development
                else "target_benchmark_development_leave_one_clip_out"
            ),
            "warning": (
                "All eight SCARED clips were used for both training and evaluation; "
                "these are train/development results, not held-out evidence."
                if final_development
                else "SCARED datasets8/9 are benchmark-development data, not "
                "untouched validation or external generalization."
            ),
            "clips": list(CLIPS),
            "held_out_unit": (
                "none; all eight evaluation clips were used in training"
                if final_development
                else "one keyframe clip; train on the other seven clips"
            ),
            "selection": (
                "recipe and equal-ensemble weight frozen from the preceding LOCO study"
                if final_development
                else "no held-clip tuning; fixed seed0 recipe for all eight folds"
            ),
            "training": {
                "initialization": (
                    "checkpoints/vda_lora_promotion/"
                    "control_fp32_224_lr3e5_500/model_000500.pth"
                ),
                "adaptation_mode": "full_core",
                "steps": 100,
                "learning_rate": 1e-5,
                "weight_decay": 1e-5,
                "sample_len": 5,
                "crop_size": [256, 512],
                "train_iters": 6,
                "seed": 0,
            },
            "evaluation": {
                "frames_per_clip": 20,
                "input_height": 512,
                "inference_iterations": 20,
                "aggregation": "mean per frame, then macro mean over eight clips",
            },
            "acceptance_rule": (
                "fixed equal ensemble improves macro EPE, Bad1, and Bad2 "
                "versus promoted"
                if final_development
                else "adapted macro improves EPE, Bad1, and Bad2 versus promoted, "
                "and at least 6/8 clips improve all three metrics"
            ),
        },
        "summary": {
            "adapted": summaries["adapted"],
            "promoted": summaries["promoted"],
            "expert": summaries["expert"],
            "relative_improvement_vs_promoted_pct": {
                metric: (
                    100.0
                    * (summaries["promoted"][metric] - summaries["adapted"][metric])
                    / summaries["promoted"][metric]
                )
                for metric in METRICS
            },
            "macro_wins_vs_promoted": overall_wins,
            "clips_winning_all_three_vs_promoted": all_three_wins,
            "accepted": overall_wins["all_three"] and all_three_wins >= 6,
        },
        "per_clip": per_clip,
        "fixed_equal_ensemble": {
            "status": "fixed_engineering_recipe_not_method_innovation",
            "definition": "0.5 * promoted + 0.5 * LOCO adapted disparity",
            "selection": "weight fixed before evaluation; no alpha sweep or GT selection",
            "summary": {
                "metrics": equal_summary,
                "relative_improvement_vs_promoted_pct": {
                    metric: (
                        100.0
                        * (
                            summaries["promoted"][metric]
                            - equal_summary[metric]
                        )
                        / summaries["promoted"][metric]
                    )
                    for metric in METRICS
                },
                "macro_wins_vs_promoted": equal_wins,
                "clips_winning_all_three_vs_promoted": equal_all_three_count,
                "accepted": equal_wins["all_three"]
                and (final_development or equal_all_three_count >= 6),
            },
            "per_clip": {
                clip: {
                    "metrics": equal_per_clip[clip],
                    "wins_vs_promoted": equal_clip_wins[clip],
                }
                for clip in CLIPS
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output["summary"], indent=2))


if __name__ == "__main__":
    main()
