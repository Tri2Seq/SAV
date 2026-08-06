"""Leave-one-dataset-out evaluation of frozen spatial residual fusion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


ALPHAS = (0.25, 0.5, 0.75, 1.0)
SIGMAS = (4, 8, 16, 32)
METRICS = ("epe_px", "bad1_pct", "bad2_pct")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--promoted_root", type=Path, required=True)
    parser.add_argument("--expert_root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def config_name(alpha: float, sigma: int) -> str:
    return f"alpha{alpha:.2f}_sigma{sigma}"


def metrics(prediction: np.ndarray, target: np.ndarray, valid: np.ndarray) -> dict:
    error = np.abs(prediction[valid] - target[valid])
    return {
        "epe_px": float(error.mean()),
        "bad1_pct": float((error > 1.0).mean() * 100.0),
        "bad2_pct": float((error > 2.0).mean() * 100.0),
    }


def mean_rows(rows: list[dict]) -> dict:
    return {
        metric: float(np.mean([row[metric] for row in rows]))
        for metric in METRICS
    }


def subset_mean(per_clip: dict[str, dict], clips: list[str]) -> dict:
    return mean_rows([per_clip[clip] for clip in clips])


def objective(fused: dict, promoted: dict) -> float:
    return float(
        np.mean([fused[metric] / promoted[metric] for metric in METRICS])
    )


def main() -> None:
    args = parse_args()
    configs = [
        (alpha, sigma, config_name(alpha, sigma))
        for alpha in ALPHAS
        for sigma in SIGMAS
    ]
    clip_names = sorted(path.name for path in args.promoted_root.iterdir() if path.is_dir())
    references = {"promoted": {}, "expert": {}}
    fused = {name: {} for _, _, name in configs}
    frequency = {
        sigma: {
            clip: {
                branch: {"low_frequency_mae": [], "high_frequency_mae": []}
                for branch in ("promoted", "expert")
            }
            for clip in clip_names
        }
        for sigma in SIGMAS
    }

    for clip in clip_names:
        dataset, keyframe = clip.split("_")
        data_dir = (
            args.data_root
            / f"dataset_{dataset.removeprefix('d')}"
            / f"keyframe_{keyframe.removeprefix('k')}"
            / "data/disparity"
        )
        gt_paths = sorted(data_dir.glob("*.png"))[: args.max_frames]
        frame_rows = {"promoted": [], "expert": []}
        fusion_rows = {name: [] for _, _, name in configs}
        for frame, gt_path in enumerate(gt_paths):
            promoted = np.load(
                args.promoted_root / clip / f"disparity_{frame:05d}.npy"
            ).astype(np.float32)
            expert = np.load(
                args.expert_root / clip / f"disparity_{frame:05d}.npy"
            ).astype(np.float32)
            target = (
                cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
                / 128.0
            )
            valid = (
                (target > 0)
                & np.isfinite(promoted)
                & (promoted > 0)
                & np.isfinite(expert)
                & (expert > 0)
            )
            frame_rows["promoted"].append(metrics(promoted, target, valid))
            frame_rows["expert"].append(metrics(expert, target, valid))
            residual = expert - promoted
            valid_float = valid.astype(np.float32)
            errors = {
                "promoted": promoted - target,
                "expert": expert - target,
            }
            for sigma in SIGMAS:
                low_frequency = cv2.GaussianBlur(
                    residual,
                    (0, 0),
                    sigmaX=sigma,
                    sigmaY=sigma,
                    borderType=cv2.BORDER_REFLECT101,
                )
                support = cv2.GaussianBlur(
                    valid_float,
                    (0, 0),
                    sigmaX=sigma,
                    sigmaY=sigma,
                    borderType=cv2.BORDER_REFLECT101,
                )
                for branch, error in errors.items():
                    low_error = cv2.GaussianBlur(
                        error * valid_float,
                        (0, 0),
                        sigmaX=sigma,
                        sigmaY=sigma,
                        borderType=cv2.BORDER_REFLECT101,
                    ) / np.maximum(support, 1e-6)
                    frequency[sigma][clip][branch]["low_frequency_mae"].append(
                        float(np.abs(low_error[valid]).mean())
                    )
                    frequency[sigma][clip][branch]["high_frequency_mae"].append(
                        float(np.abs((error - low_error)[valid]).mean())
                    )
                for alpha in ALPHAS:
                    name = config_name(alpha, sigma)
                    prediction = promoted + alpha * low_frequency
                    fusion_rows[name].append(metrics(prediction, target, valid))
        references["promoted"][clip] = mean_rows(frame_rows["promoted"])
        references["expert"][clip] = mean_rows(frame_rows["expert"])
        for name in fused:
            fused[name][clip] = mean_rows(fusion_rows[name])
        print(f"Evaluated {clip}", flush=True)

    datasets = tuple(range(1, 8))
    train_fold_objectives = {name: [] for _, _, name in configs}
    heldout_fold_objectives = {name: [] for _, _, name in configs}
    folds = {}
    for held_dataset in datasets:
        held_clips = [
            clip for clip in clip_names if clip.startswith(f"d{held_dataset}_")
        ]
        train_clips = [clip for clip in clip_names if clip not in held_clips]
        train_promoted = subset_mean(references["promoted"], train_clips)
        held_promoted = subset_mean(references["promoted"], held_clips)
        train_scores = {}
        for _, _, name in configs:
            score = objective(subset_mean(fused[name], train_clips), train_promoted)
            train_scores[name] = score
            train_fold_objectives[name].append(score)
            heldout_fold_objectives[name].append(
                objective(subset_mean(fused[name], held_clips), held_promoted)
            )
        selected = min(train_scores, key=lambda name: (train_scores[name], name))
        held_expert = subset_mean(references["expert"], held_clips)
        held_fused = subset_mean(fused[selected], held_clips)
        folds[f"dataset{held_dataset}"] = {
            "held_clips": held_clips,
            "selected_config_from_other_six_datasets": selected,
            "train_objective_J": train_scores[selected],
            "held_out": {
                "promoted": held_promoted,
                "expert": held_expert,
                "fusion": held_fused,
                "objective_J_vs_promoted": objective(held_fused, held_promoted),
            },
        }

    mean_train_objective = {
        name: float(np.mean(values))
        for name, values in train_fold_objectives.items()
    }
    mean_heldout_objective = {
        name: float(np.mean(values))
        for name, values in heldout_fold_objectives.items()
    }
    heldout_objective_by_config = {
        name: {
            f"dataset{dataset}": float(values[index])
            for index, dataset in enumerate(datasets)
        }
        for name, values in heldout_fold_objectives.items()
    }
    frozen = min(
        mean_heldout_objective,
        key=lambda name: (mean_heldout_objective[name], name),
    )
    frozen_sigma = int(frozen.rsplit("sigma", 1)[1])
    overall = {
        "promoted": subset_mean(references["promoted"], clip_names),
        "expert": subset_mean(references["expert"], clip_names),
        "fusion": subset_mean(fused[frozen], clip_names),
    }
    per_dataset = {}
    for dataset in datasets:
        clips = [clip for clip in clip_names if clip.startswith(f"d{dataset}_")]
        per_dataset[f"dataset{dataset}"] = {
            "promoted": subset_mean(references["promoted"], clips),
            "expert": subset_mean(references["expert"], clips),
            "fusion": subset_mean(fused[frozen], clips),
        }

    improvement_counts = {}
    for reference in ("promoted", "expert"):
        improvement_counts[reference] = {
            metric: sum(
                fused[frozen][clip][metric] < references[reference][clip][metric]
                for clip in clip_names
            )
            for metric in METRICS
        }
        improvement_counts[reference]["all_three"] = sum(
            all(
                fused[frozen][clip][metric] < references[reference][clip][metric]
                for metric in METRICS
            )
            for clip in clip_names
        )

    overall_beats_both = all(
        overall["fusion"][metric] < overall[reference][metric]
        for reference in ("promoted", "expert")
        for metric in METRICS
    )
    required_clip_count = int(np.ceil(0.75 * len(clip_names)))
    frequency_per_clip = {
        clip: {
            branch: {
                name: float(np.mean(values))
                for name, values in frequency[frozen_sigma][clip][branch].items()
            }
            for branch in ("promoted", "expert")
        }
        for clip in clip_names
    }
    frequency_overall = {
        branch: {
            name: float(
                np.mean(
                    [
                        frequency_per_clip[clip][branch][name]
                        for clip in clip_names
                    ]
                )
            )
            for name in ("low_frequency_mae", "high_frequency_mae")
        }
        for branch in ("promoted", "expert")
    }
    frequency_pattern_count = sum(
        frequency_per_clip[clip]["expert"]["low_frequency_mae"]
        < frequency_per_clip[clip]["promoted"]["low_frequency_mae"]
        and frequency_per_clip[clip]["promoted"]["high_frequency_mae"]
        < frequency_per_clip[clip]["expert"]["high_frequency_mae"]
        for clip in clip_names
    )
    output = {
        "protocol": {
            "status": "source_leave_one_dataset_out",
            "data": "SCARED datasets1-7 only; dataset8/9 not read or used",
            "clips": len(clip_names),
            "frames_per_clip": args.max_frames,
            "formula": "d_f = d_p + alpha * Gaussian_sigma(d_e - d_p)",
            "predeclared_grid": {
                "alpha": list(ALPHAS),
                "sigma_native_px": list(SIGMAS),
            },
            "selection_objective": (
                "J=(EPE_f/EPE_p + Bad1_f/Bad1_p + Bad2_f/Bad2_p)/3 "
                "on the six training datasets"
            ),
            "aggregation": "frame mean, then clip macro mean",
        },
        "leave_one_dataset_out": {
            "folds": folds,
            "mean_train_J_by_config": mean_train_objective,
            "heldout_J_by_config_and_dataset": heldout_objective_by_config,
            "mean_heldout_J_by_config": mean_heldout_objective,
        },
        "global_frozen_selection": {
            "config": frozen,
            "selection_basis": "minimum mean held-out J across seven folds",
            "mean_heldout_J": mean_heldout_objective[frozen],
            "mean_train_J_reported_only": mean_train_objective[frozen],
        },
        "source_results": {
            "overall": overall,
            "per_dataset": per_dataset,
            "per_clip": {
                clip: {
                    "promoted": references["promoted"][clip],
                    "expert": references["expert"][clip],
                    "fusion": fused[frozen][clip],
                }
                for clip in clip_names
            },
            "improved_clip_counts": improvement_counts,
        },
        "frequency_diagnostic": {
            "used_for_selection": False,
            "sigma_native_px": frozen_sigma,
            "definition": (
                "mask-normalized Gaussian decomposition of each branch GT "
                "error; high-frequency error is error minus low-pass error"
            ),
            "overall": frequency_overall,
            "per_clip": frequency_per_clip,
            "expert_lower_low_frequency_mae_clips": sum(
                frequency_per_clip[clip]["expert"]["low_frequency_mae"]
                < frequency_per_clip[clip]["promoted"]["low_frequency_mae"]
                for clip in clip_names
            ),
            "promoted_lower_high_frequency_mae_clips": sum(
                frequency_per_clip[clip]["promoted"]["high_frequency_mae"]
                < frequency_per_clip[clip]["expert"]["high_frequency_mae"]
                for clip in clip_names
            ),
            "both_expected_relations_hold_clips": frequency_pattern_count,
        },
        "acceptance": {
            "overall_fusion_beats_promoted_and_expert_on_all_three_metrics": (
                overall_beats_both
            ),
            "required_clip_count_for_6_of_8_equivalent": required_clip_count,
            "fusion_beats_promoted_on_all_three_for_required_clips": (
                improvement_counts["promoted"]["all_three"] >= required_clip_count
            ),
            "accepted": (
                overall_beats_both
                and improvement_counts["promoted"]["all_three"]
                >= required_clip_count
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output["global_frozen_selection"], indent=2))
    print(json.dumps(output["source_results"]["overall"], indent=2))
    print(json.dumps(output["acceptance"], indent=2))


if __name__ == "__main__":
    main()
