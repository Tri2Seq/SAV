"""GT-only pixel-mixture headroom between frozen promoted and expert branches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


METRICS = ("epe_px", "bad1_pct", "bad2_pct")
SPATIAL = (
    "expert_selected_fraction",
    "branch_neighbor_consistency",
    "branch_total_variation",
    "convex_mean_expert_weight",
    "convex_interior_fraction",
    "convex_expert_endpoint_fraction",
    "convex_weight_total_variation",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_data_root", type=Path, required=True)
    parser.add_argument("--source_promoted_root", type=Path, required=True)
    parser.add_argument("--source_expert_root", type=Path, required=True)
    parser.add_argument("--target_data_root", type=Path, required=True)
    parser.add_argument("--target_promoted_root", type=Path, required=True)
    parser.add_argument("--target_expert_root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def disparity_metrics(
    prediction: np.ndarray, target: np.ndarray, valid: np.ndarray
) -> dict:
    error = np.abs(prediction[valid] - target[valid])
    return {
        "epe_px": float(error.mean()),
        "bad1_pct": float((error > 1.0).mean() * 100.0),
        "bad2_pct": float((error > 2.0).mean() * 100.0),
    }


def neighbor_stats(
    selection: np.ndarray, weight: np.ndarray, valid: np.ndarray
) -> dict:
    equal = 0
    changes = 0
    weight_change = 0.0
    pairs = 0
    for axis in (0, 1):
        if axis == 0:
            pair_valid = valid[1:] & valid[:-1]
            first_selection, second_selection = selection[1:], selection[:-1]
            first_weight, second_weight = weight[1:], weight[:-1]
        else:
            pair_valid = valid[:, 1:] & valid[:, :-1]
            first_selection, second_selection = selection[:, 1:], selection[:, :-1]
            first_weight, second_weight = weight[:, 1:], weight[:, :-1]
        count = int(pair_valid.sum())
        pairs += count
        equal += int((first_selection[pair_valid] == second_selection[pair_valid]).sum())
        changes += int((first_selection[pair_valid] != second_selection[pair_valid]).sum())
        weight_change += float(
            np.abs(first_weight[pair_valid] - second_weight[pair_valid]).sum()
        )
    return {
        "expert_selected_fraction": float(selection[valid].mean()),
        "branch_neighbor_consistency": equal / pairs,
        "branch_total_variation": changes / pairs,
        "convex_mean_expert_weight": float(weight[valid].mean()),
        "convex_interior_fraction": float(
            ((weight[valid] > 1e-6) & (weight[valid] < 1.0 - 1e-6)).mean()
        ),
        "convex_expert_endpoint_fraction": float(
            (weight[valid] >= 1.0 - 1e-6).mean()
        ),
        "convex_weight_total_variation": weight_change / pairs,
    }


def mean_dict(rows: list[dict], keys: tuple[str, ...]) -> dict:
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in keys
    }


def relative_improvement(reference: dict, method: dict) -> dict:
    return {
        metric: float((reference[metric] - method[metric]) / reference[metric] * 100.0)
        for metric in METRICS
    }


def evaluate_split(
    data_root: Path,
    promoted_root: Path,
    expert_root: Path,
    max_frames: int,
) -> dict:
    clips = sorted(path.name for path in promoted_root.iterdir() if path.is_dir())
    per_clip = {}
    for clip in clips:
        dataset, keyframe = clip.split("_")
        gt_paths = sorted(
            (
                data_root
                / f"dataset_{dataset.removeprefix('d')}"
                / f"keyframe_{keyframe.removeprefix('k')}"
                / "data/disparity"
            ).glob("*.png")
        )[:max_frames]
        metric_rows = {
            name: [] for name in ("promoted", "expert", "branch_oracle", "convex_oracle")
        }
        spatial_rows = []
        for frame, gt_path in enumerate(gt_paths):
            promoted = np.load(
                promoted_root / clip / f"disparity_{frame:05d}.npy"
            ).astype(np.float32)
            expert = np.load(
                expert_root / clip / f"disparity_{frame:05d}.npy"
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
            promoted_error = np.abs(promoted - target)
            expert_error = np.abs(expert - target)
            select_expert = expert_error < promoted_error
            branch_oracle = np.where(select_expert, expert, promoted)

            denominator = expert - promoted
            weight = np.zeros_like(promoted, dtype=np.float32)
            distinct = np.abs(denominator) > 1e-6
            weight[distinct] = np.clip(
                (target[distinct] - promoted[distinct]) / denominator[distinct],
                0.0,
                1.0,
            )
            convex_oracle = promoted + weight * denominator

            for name, prediction in (
                ("promoted", promoted),
                ("expert", expert),
                ("branch_oracle", branch_oracle),
                ("convex_oracle", convex_oracle),
            ):
                metric_rows[name].append(
                    disparity_metrics(prediction, target, valid)
                )
            spatial_rows.append(neighbor_stats(select_expert, weight, valid))

        metrics = {
            name: mean_dict(rows, METRICS) for name, rows in metric_rows.items()
        }
        per_clip[clip] = {
            "metrics": metrics,
            "relative_improvement_vs_promoted_percent": {
                name: relative_improvement(metrics["promoted"], metrics[name])
                for name in ("branch_oracle", "convex_oracle")
            },
            "selection_map": mean_dict(spatial_rows, SPATIAL),
        }
        print(f"Evaluated {clip}", flush=True)

    overall_metrics = {
        name: mean_dict(
            [row["metrics"][name] for row in per_clip.values()],
            METRICS,
        )
        for name in ("promoted", "expert", "branch_oracle", "convex_oracle")
    }
    return {
        "clips": len(clips),
        "overall": {
            "metrics": overall_metrics,
            "relative_improvement_vs_promoted_percent": {
                name: relative_improvement(
                    overall_metrics["promoted"], overall_metrics[name]
                )
                for name in ("branch_oracle", "convex_oracle")
            },
            "selection_map": mean_dict(
                [row["selection_map"] for row in per_clip.values()],
                SPATIAL,
            ),
        },
        "per_clip": per_clip,
    }


def main() -> None:
    args = parse_args()
    output = {
        "protocol": {
            "status": "gt_only_unattainable_headroom_diagnostic",
            "warning": (
                "Both oracles read ground truth per pixel. They are not methods, "
                "deployable results, or evidence that a gate can attain this bound."
            ),
            "branch_oracle": (
                "select the endpoint with lower absolute GT error independently "
                "at every valid pixel"
            ),
            "convex_oracle": (
                "w=clip((gt-promoted)/(expert-promoted),0,1), then "
                "prediction=promoted+w*(expert-promoted)"
            ),
            "aggregation": "frame mean, then clip macro mean",
            "frames_per_clip": args.max_frames,
        },
        "source_datasets1_7": evaluate_split(
            args.source_data_root,
            args.source_promoted_root,
            args.source_expert_root,
            args.max_frames,
        ),
        "target_datasets8_9": evaluate_split(
            args.target_data_root,
            args.target_promoted_root,
            args.target_expert_root,
            args.max_frames,
        ),
    }
    output["target_datasets8_9"]["warning"] = (
        "Datasets8/9 participated in prior benchmark development; not untouched."
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    for split in ("source_datasets1_7", "target_datasets8_9"):
        print(split)
        print(json.dumps(output[split]["overall"], indent=2))


if __name__ == "__main__":
    main()
