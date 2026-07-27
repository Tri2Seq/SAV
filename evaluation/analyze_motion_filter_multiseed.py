"""Analyze the frozen motion-aligned filter over five adaptation seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analyze_lfrp_controls import (
    DRENDS_METRICS,
    DRENDS_SEQUENCES,
    SCARED_CLIPS,
    SCARED_METRICS,
    bootstrap_indices,
    drends_path,
    paired_summary,
    read_values,
    scared_path,
)


METHODS = ("direct", "gaussian", "motion")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, default=Path("results"))
    parser.add_argument("--draws", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def load_scared(root: Path, method: str) -> np.ndarray:
    rows = []
    for seed in range(5):
        paths = []
        for dataset, keyframe in SCARED_CLIPS:
            if method == "motion":
                paths.append(
                    root
                    / (
                        "motion_filter_adapted_flow_test_"
                        f"seed{seed}_d{dataset}_k{keyframe}.json"
                    )
                )
            else:
                control = (
                    "direct" if method == "direct" else "adapted_gauss5"
                )
                paths.append(
                    scared_path(
                        root, control, seed, dataset, keyframe
                    )
                )
        rows.append(read_values(paths, SCARED_METRICS))
    return np.stack(rows)


def load_drends(root: Path, method: str) -> np.ndarray:
    rows = []
    for seed in range(5):
        paths = []
        for sequence in DRENDS_SEQUENCES:
            if method == "motion":
                paths.append(
                    root
                    / (
                        "motion_filter_adapted_flow_drends_"
                        f"seed{seed}_seq{sequence:02d}.json"
                    )
                )
            else:
                control = (
                    "direct" if method == "direct" else "adapted_gauss5"
                )
                paths.append(
                    drends_path(root, control, seed, sequence)
                )
        rows.append(read_values(paths, DRENDS_METRICS))
    return np.stack(rows)


def summarize(
    values: dict[str, np.ndarray],
    metric_names: tuple[str, ...],
    groups: np.ndarray,
    draws: int,
    rng: np.random.Generator,
) -> dict:
    clip_indices = bootstrap_indices(groups, rng, draws)
    output = {}
    for method, method_values in values.items():
        output[method] = {}
        for column, metric in enumerate(metric_names):
            entry = {
                "mean": float(method_values[:, :, column].mean()),
                "seed_means": method_values[
                    :, :, column
                ].mean(axis=1).tolist(),
            }
            if method != "direct":
                entry["vs_direct"] = paired_summary(
                    method_values[:, :, column],
                    values["direct"][:, :, column],
                    clip_indices,
                    rng,
                )
            if method == "motion":
                entry["vs_gaussian"] = paired_summary(
                    method_values[:, :, column],
                    values["gaussian"][:, :, column],
                    clip_indices,
                    rng,
                )
            output[method][metric] = entry
    return output


def main() -> None:
    args = parse_args()
    scared = {
        method: load_scared(args.results_dir, method)
        for method in METHODS
    }
    drends = {
        method: load_drends(args.results_dir, method)
        for method in METHODS
    }
    rng = np.random.default_rng(args.seed)
    output = {
        "protocol": {
            "seeds": list(range(5)),
            "scared_videos": "d8/d9 k0--3; static k4 excluded",
            "drends_sequences": "Seq00--02",
            "motion_filter": (
                "centered radius 2, sigma 1, RAFT-small flow-cycle "
                "confidence, adapted-disparity mean"
            ),
            "draws": args.draws,
        },
        "scared": summarize(
            scared,
            tuple(SCARED_METRICS),
            np.asarray([dataset for dataset, _ in SCARED_CLIPS]),
            args.draws,
            rng,
        ),
        "drends": summarize(
            drends,
            tuple(DRENDS_METRICS),
            np.zeros(len(DRENDS_SEQUENCES), dtype=int),
            args.draws,
            rng,
        ),
    }
    rendered = json.dumps(output, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
