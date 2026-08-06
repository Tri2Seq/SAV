"""Evaluate the source-frozen clip-level ZNCC-w5 branch selector on d8/d9."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from evaluate_fast_bida_selector import (
    SCARED_DISPARITY_SCALE,
    candidate_costs,
    census_features,
    grayscale,
    load_image,
)


WINDOW = 5
CLIPS = tuple(f"d{dataset}_k{keyframe}" for dataset in (8, 9) for keyframe in range(4))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--promoted_root", type=Path, required=True)
    parser.add_argument("--expert_root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    rows = {}
    for clip in CLIPS:
        dataset, keyframe = clip.split("_")
        data_dir = (
            args.data_root
            / f"dataset_{dataset.removeprefix('d')}"
            / f"keyframe_{keyframe.removeprefix('k')}"
            / "data"
        )
        left_paths = sorted((data_dir / "left_rectified").glob("*.png"))
        right_paths = sorted((data_dir / "right_rectified").glob("*.png"))
        gt_paths = sorted((data_dir / "disparity").glob("*.png"))
        costs = {"promoted": [], "expert": []}
        errors = {"promoted": [], "expert": []}
        for frame in range(args.max_frames):
            left_gray = grayscale(load_image(left_paths[frame]))
            right_gray = grayscale(load_image(right_paths[frame]))
            left_census, indices = census_features(left_gray)
            right_census, _ = census_features(right_gray)
            outputs = {}
            disparities = {}
            for branch, root in (
                ("promoted", args.promoted_root),
                ("expert", args.expert_root),
            ):
                disparity = torch.from_numpy(
                    np.load(root / clip / f"disparity_{frame:05d}.npy")
                ).cuda()
                disparities[branch] = disparity
                outputs[branch] = candidate_costs(
                    left_gray,
                    right_gray,
                    left_census,
                    right_census,
                    indices,
                    disparity,
                )
            promoted_costs, promoted_masks = outputs["promoted"]
            expert_costs, expert_masks = outputs["expert"]
            common = (
                promoted_masks["zncc"][WINDOW]
                & expert_masks["zncc"][WINDOW]
            )
            costs["promoted"].append(
                float(promoted_costs["zncc"][WINDOW][common].median())
            )
            costs["expert"].append(
                float(expert_costs["zncc"][WINDOW][common].median())
            )
            target = torch.from_numpy(
                cv2.imread(
                    str(gt_paths[frame]), cv2.IMREAD_UNCHANGED
                ).astype(np.float32)
                / SCARED_DISPARITY_SCALE
            ).cuda()
            valid = (
                (target > 0)
                & torch.isfinite(disparities["promoted"])
                & (disparities["promoted"] > 0)
                & torch.isfinite(disparities["expert"])
                & (disparities["expert"] > 0)
            )
            for branch in ("promoted", "expert"):
                errors[branch].append(
                    float((disparities[branch][valid] - target[valid]).abs().mean())
                )

        clip_costs = {
            branch: float(np.median(values)) for branch, values in costs.items()
        }
        clip_errors = {
            branch: float(np.mean(values)) for branch, values in errors.items()
        }
        selected = (
            "expert"
            if clip_costs["expert"] < clip_costs["promoted"]
            else "promoted"
        )
        rows[clip] = {
            "selected_branch": selected,
            "selected_epe_px": clip_errors[selected],
            "promoted_epe_px": clip_errors["promoted"],
            "expert_epe_px": clip_errors["expert"],
            "promoted_zncc_cost": clip_costs["promoted"],
            "expert_zncc_cost": clip_costs["expert"],
            "selection_correct": selected
            == (
                "expert"
                if clip_errors["expert"] < clip_errors["promoted"]
                else "promoted"
            ),
        }
        print(f"Evaluated {clip}: selected {selected}", flush=True)

    promoted_macro = float(np.mean([row["promoted_epe_px"] for row in rows.values()]))
    expert_macro = float(np.mean([row["expert_epe_px"] for row in rows.values()]))
    selected_macro = float(np.mean([row["selected_epe_px"] for row in rows.values()]))
    oracle_macro = float(
        np.mean(
            [
                min(row["promoted_epe_px"], row["expert_epe_px"])
                for row in rows.values()
            ]
        )
    )
    p95_route_macro = float(
        np.mean(
            [
                row["expert_epe_px"] if clip == "d9_k3" else row["promoted_epe_px"]
                for clip, row in rows.items()
            ]
        )
    )
    output = {
        "protocol": {
            "status": "target_benchmark_development_diagnostic_not_untouched",
            "warning": (
                "SCARED datasets8/9 participated in prior method development; "
                "this is not untouched validation or external generalization."
            ),
            "selector": "source-frozen clip-level grayscale ZNCC, window5",
            "selector_uses_gt": False,
            "aggregation": (
                "median over common visible pixels per frame, then median "
                "over the first 20 frames"
            ),
            "branches": {
                "promoted": "height512, iterations20",
                "expert": "height224, iterations2",
            },
        },
        "summary": {
            "always_promoted_macro_epe_px": promoted_macro,
            "reported_always_promoted_reference_epe_px": 1.507658,
            "always_expert_macro_epe_px": expert_macro,
            "zncc_w5_macro_epe_px": selected_macro,
            "change_vs_always_promoted_epe_px": selected_macro - promoted_macro,
            "routing_accuracy": float(
                np.mean([row["selection_correct"] for row in rows.values()])
            ),
            "oracle_macro_epe_px": oracle_macro,
            "oracle_regret_epe_px": selected_macro - oracle_macro,
            "selected_expert_clips": [
                clip for clip, row in rows.items()
                if row["selected_branch"] == "expert"
            ],
            "recomputed_p95_raw_route_macro_epe_px": p95_route_macro,
            "reported_p95_raw_route_reference_epe_px": 1.436825,
        },
        "per_clip": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output["summary"], indent=2))


if __name__ == "__main__":
    main()
