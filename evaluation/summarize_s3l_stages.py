#!/usr/bin/env python3
"""Summarize stage-1/2/3 S3L results while keeping aggregation scopes explicit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


LOWER_IS_BETTER = {"abs_rel", "sq_rel", "rmse", "rmse_log", "depth_mae_mm", "epe_px", "bad2"}


def relative_change(before: float, after: float, metric: str) -> float:
    sign = 1.0 if metric in LOWER_IS_BETTER else -1.0
    return sign * (before - after) / max(abs(before), 1e-12) * 100.0


def latex_table(rows: dict[str, dict], scope: str) -> str:
    metrics = ("abs_rel", "rmse", "depth_mae_mm", "epe_px", "bad2", "delta1")
    labels = {
        "abs_rel": "AbsRel", "rmse": "RMSE (mm)", "depth_mae_mm": "MAE (mm)",
        "epe_px": "EPE (px)", "bad2": "Bad2", "delta1": "$\\delta_1$",
    }
    lines = [
        "\\begin{tabular}{l" + "r" * len(metrics) + "}",
        "\\toprule",
        "Model & " + " & ".join(labels[m] for m in metrics) + " \\\\",
        "\\midrule",
    ]
    for name, payload in rows.items():
        values = payload[scope]
        formatted = [f"{values[m]:.4f}" for m in metrics]
        lines.append(name + " & " + " & ".join(formatted) + " \\\\")
    lines.extend(("\\bottomrule", "\\end{tabular}"))
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1", required=True, type=Path)
    parser.add_argument("--stage2", required=True, type=Path)
    parser.add_argument("--stage3", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--latex-output", type=Path)
    args = parser.parse_args()
    paths = {"Stage 1 stereo": args.stage1, "Stage 2 stereo-video": args.stage2, "Stage 3 mono-video": args.stage3}
    rows = {name: json.loads(path.read_text()) for name, path in paths.items()}
    clip_sets = [set(payload["per_clip"]) for payload in rows.values()]
    if any(clips != clip_sets[0] for clips in clip_sets[1:]):
        raise ValueError("Stage evaluations do not cover the same clips")

    comparisons = {}
    ordered = list(rows)
    for before_name, after_name in zip(ordered, ordered[1:]):
        key = f"{before_name} -> {after_name}"
        comparisons[key] = {}
        for scope in ("macro_equal_clip", "pooled_valid_pixel"):
            comparisons[key][scope] = {
                metric: relative_change(rows[before_name][scope][metric], rows[after_name][scope][metric], metric)
                for metric in LOWER_IS_BETTER | {"delta1", "delta2", "delta3"}
            }
        comparisons[key]["positive_clips_depth_mae"] = sum(
            rows[after_name]["per_clip"][clip]["depth_mae_mm"]
            < rows[before_name]["per_clip"][clip]["depth_mae_mm"]
            for clip in clip_sets[0]
        )

    result = {
        "aggregation_warning": "macro_equal_clip and pooled_valid_pixel are separate estimands",
        "stages": {
            name: {
                "macro_equal_clip": payload["macro_equal_clip"],
                "pooled_valid_pixel": payload["pooled_valid_pixel"],
                "per_clip": payload["per_clip"],
            }
            for name, payload in rows.items()
        },
        "comparisons_relative_percent": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if args.latex_output is not None:
        args.latex_output.parent.mkdir(parents=True, exist_ok=True)
        args.latex_output.write_text(latex_table(rows, "macro_equal_clip"))
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
