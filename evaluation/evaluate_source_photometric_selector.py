"""GT-free clip selection between frozen promoted and expert SAV branches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluate_fast_bida_selector import (
    WINDOWS,
    candidate_costs,
    census_features,
    grayscale,
    load_image,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--promoted_root", type=Path, required=True)
    parser.add_argument("--expert_root", type=Path, required=True)
    parser.add_argument("--router_results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def selector_summary(
    clips: list[dict], costs: dict[str, dict[str, dict[str, float]]], config: str
) -> dict:
    selected_expert = {
        row["clip"]: (
            costs[config][row["clip"]]["expert"]
            < costs[config][row["clip"]]["promoted"]
        )
        for row in clips
    }
    errors = [
        row["expert_epe_px"]
        if selected_expert[row["clip"]]
        else row["promoted_epe_px"]
        for row in clips
    ]
    oracle = np.mean(
        [
            min(row["promoted_epe_px"], row["expert_epe_px"])
            for row in clips
        ]
    )
    promoted = np.mean([row["promoted_epe_px"] for row in clips])
    correct = [
        selected_expert[row["clip"]]
        == (row["expert_epe_px"] < row["promoted_epe_px"])
        for row in clips
    ]
    macro = float(np.mean(errors))
    per_dataset = {}
    for dataset in range(1, 8):
        held = [row for row in clips if row["clip"].startswith(f"d{dataset}_")]
        held_errors = [
            row["expert_epe_px"]
            if selected_expert[row["clip"]]
            else row["promoted_epe_px"]
            for row in held
        ]
        held_promoted = np.mean([row["promoted_epe_px"] for row in held])
        held_correct = [
            selected_expert[row["clip"]]
            == (row["expert_epe_px"] < row["promoted_epe_px"])
            for row in held
        ]
        held_macro = float(np.mean(held_errors))
        held_delta = float(held_macro - held_promoted)
        direction = (
            "unchanged"
            if abs(held_delta) < 1e-12
            else ("improves" if held_delta < 0 else "worsens")
        )
        per_dataset[f"dataset{dataset}"] = {
            "clips": len(held),
            "macro_epe_px": held_macro,
            "change_vs_promoted_epe_px": held_delta,
            "direction": direction,
            "routing_accuracy": float(np.mean(held_correct)),
        }
    return {
        "macro_epe_px": macro,
        "change_vs_always_promoted_epe_px": float(macro - promoted),
        "routing_accuracy": float(np.mean(correct)),
        "oracle_regret_epe_px": float(macro - oracle),
        "expert_routes": int(sum(selected_expert.values())),
        "expert_clips": [
            clip for clip, selected in selected_expert.items() if selected
        ],
        "per_clip": {
            row["clip"]: {
                "selected_branch": (
                    "expert" if selected_expert[row["clip"]] else "promoted"
                ),
                "promoted_cost": costs[config][row["clip"]]["promoted"],
                "expert_cost": costs[config][row["clip"]]["expert"],
                "promoted_epe_px": row["promoted_epe_px"],
                "expert_epe_px": row["expert_epe_px"],
            }
            for row in clips
        },
        "held_out_dataset_direction": per_dataset,
        "datasets_improved": sum(
            row["direction"] == "improves" for row in per_dataset.values()
        ),
    }


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    source = json.loads(args.router_results.read_text())
    clips = source["per_clip"]
    configs = [f"{metric}_w{window}" for metric in ("census", "zncc") for window in WINDOWS]
    frame_costs = {
        config: {
            row["clip"]: {"promoted": [], "expert": []}
            for row in clips
        }
        for config in configs
    }

    for row in clips:
        clip = row["clip"]
        dataset, keyframe = clip.split("_")
        data_dir = (
            args.data_root
            / f"dataset_{dataset.removeprefix('d')}"
            / f"keyframe_{keyframe.removeprefix('k')}"
            / "data"
        )
        left_paths = sorted((data_dir / "left_rectified").glob("*.png"))
        right_paths = sorted((data_dir / "right_rectified").glob("*.png"))
        for frame in range(args.max_frames):
            left_gray = grayscale(load_image(left_paths[frame]))
            right_gray = grayscale(load_image(right_paths[frame]))
            left_census, indices = census_features(left_gray)
            right_census, _ = census_features(right_gray)
            branch_outputs = {}
            for branch, root in (
                ("promoted", args.promoted_root),
                ("expert", args.expert_root),
            ):
                disparity = torch.from_numpy(
                    np.load(root / clip / f"disparity_{frame:05d}.npy")
                ).cuda()
                branch_outputs[branch] = candidate_costs(
                    left_gray,
                    right_gray,
                    left_census,
                    right_census,
                    indices,
                    disparity,
                )
            for metric in ("census", "zncc"):
                for window in WINDOWS:
                    config = f"{metric}_w{window}"
                    promoted_costs, promoted_masks = branch_outputs["promoted"]
                    expert_costs, expert_masks = branch_outputs["expert"]
                    common = (
                        promoted_masks[metric][window]
                        & expert_masks[metric][window]
                    )
                    frame_costs[config][clip]["promoted"].append(
                        float(promoted_costs[metric][window][common].median())
                    )
                    frame_costs[config][clip]["expert"].append(
                        float(expert_costs[metric][window][common].median())
                    )
        print(f"Evaluated {clip}", flush=True)

    costs = {
        config: {
            clip: {
                branch: float(np.median(values))
                for branch, values in branches.items()
            }
            for clip, branches in clip_costs.items()
        }
        for config, clip_costs in frame_costs.items()
    }
    selectors = {
        config: selector_summary(clips, costs, config) for config in configs
    }
    promoted_macro = source["baselines"]["always_promoted_macro_epe_px"]
    census_pass = any(
        selectors[f"census_w{window}"]["macro_epe_px"] < promoted_macro
        for window in WINDOWS
    )
    zncc_pass = any(
        selectors[f"zncc_w{window}"]["macro_epe_px"] < promoted_macro
        for window in WINDOWS
    )
    output = {
        "protocol": {
            "status": "source_in_sample_photometric_router_test",
            "warning": (
                "The expert was trained on datasets1-7; this remains source "
                "in-sample mechanism evidence."
            ),
            "selector_uses_gt": False,
            "selection_unit": "clip",
            "aggregation": (
                "median cost over the common visible pixels per frame, then "
                "median over 20 frames"
            ),
            "metrics": ["grayscale Census", "grayscale ZNCC"],
            "windows": list(WINDOWS),
            "primary_window": 5,
            "excluded_components": ["BiDAStabilizer", "LightGlue"],
        },
        "references": source["baselines"],
        "selectors": selectors,
        "decision": {
            "census_beats_always_promoted_in_any_window": census_pass,
            "zncc_beats_always_promoted_in_any_window": zncc_pass,
            "router_closed": not census_pass and not zncc_pass,
            "criterion": (
                "Close the router if neither Census nor ZNCC beats "
                "always-promoted in any existing window."
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output["decision"], indent=2))
    for config in configs:
        row = selectors[config]
        print(
            f"{config}: EPE={row['macro_epe_px']:.6f}, "
            f"delta={row['change_vs_always_promoted_epe_px']:+.6f}, "
            f"accuracy={row['routing_accuracy']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
