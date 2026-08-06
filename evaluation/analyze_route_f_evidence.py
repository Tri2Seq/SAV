"""Summarize Route F component attribution and clip-level uncertainty."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CLIPS = tuple(f"d{dataset}k{keyframe}" for dataset in (8, 9) for keyframe in range(4))


def headline_epe(path: Path) -> float:
    return float(json.loads(path.read_text())["headline"]["disparity"]["epe_px"])


def stratified_bootstrap(delta: np.ndarray, draws: int = 10000) -> dict:
    rng = np.random.default_rng(20260730)
    samples = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        indices = np.concatenate(
            [rng.choice(np.arange(start, start + 4), 4, replace=True) for start in (0, 4)]
        )
        samples[draw] = delta[indices].mean()
    low, high = np.percentile(samples, (2.5, 97.5))
    return {
        "mean_delta_epe_px": float(delta.mean()),
        "ci95_delta_epe_px": [float(low), float(high)],
        "probability_improvement": float(np.mean(samples < 0)),
        "improved_clips": int(np.sum(delta < 0)),
        "num_clips": int(delta.size),
    }


def main() -> None:
    promoted = {
        clip: headline_epe(
            RESULTS
            / f"resolution_scale_reference_control500_h512_{clip[:2]}_{clip[2:]}.json"
        )
        for clip in CLIPS
    }
    route_summary = json.loads(
        (RESULTS / "lightglue_calibration/combination_summary.json").read_text()
    )["route_f_current_h512_bida_plus_step100_h224_i2_d9k3"]

    stages = {
        "promoted_h512": promoted.copy(),
        "resolution_early_exit_only": promoted.copy(),
        "expert_continuation": promoted.copy(),
        "expert_plus_bida": {
            clip: float(route_summary["per_clip"][clip]["baseline_epe_px"])
            for clip in CLIPS
        },
        "full_with_lightglue": {
            clip: float(route_summary["per_clip"][clip]["calibrated_epe_px"])
            for clip in CLIPS
        },
    }
    stages["resolution_early_exit_only"]["d9k3"] = headline_epe(
        RESULTS / "resolution_scale_control500_h224_i2_d9k3.json"
    )
    stages["expert_continuation"]["d9k3"] = headline_epe(
        RESULTS / "highres_continuation/step100_h224_i2/d9_k3.json"
    )

    stage_macros = {
        name: float(np.mean([values[clip] for clip in CLIPS]))
        for name, values in stages.items()
    }
    component_changes = {}
    ordered = tuple(stages)
    for previous, current in zip(ordered, ordered[1:]):
        component_changes[f"{previous}_to_{current}"] = (
            stage_macros[current] - stage_macros[previous]
        )

    baseline = np.array([promoted[clip] for clip in CLIPS])
    final = np.array([stages["full_with_lightglue"][clip] for clip in CLIPS])
    leave_one_out = []
    for index, clip in enumerate(CLIPS):
        keep = np.arange(len(CLIPS)) != index
        leave_one_out.append(
            {
                "held_out_clip": clip,
                "macro_delta_epe_px": float((final[keep] - baseline[keep]).mean()),
                "relative_gain_percent": float(
                    100 * (baseline[keep].mean() - final[keep].mean())
                    / baseline[keep].mean()
                ),
            }
        )

    output = {
        "protocol": {
            "clips": list(CLIPS),
            "frames_per_clip": 20,
            "selection_status": "dataset8/9 benchmark-development",
            "bootstrap_unit": "clip, stratified within dataset8 and dataset9",
            "bootstrap_draws": 10000,
        },
        "stage_macro_epe_px": stage_macros,
        "component_absolute_changes_epe_px": component_changes,
        "per_clip_epe_px": stages,
        "each_stage_vs_promoted": {
            name: stratified_bootstrap(
                np.array([values[clip] for clip in CLIPS]) - baseline
            )
            for name, values in stages.items()
            if name != "promoted_h512"
        },
        "final_vs_promoted": stratified_bootstrap(final - baseline),
        "leave_one_clip_out": leave_one_out,
    }
    output_path = RESULTS / "auto_review_round1/route_f_evidence.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
