"""Analyze single-seed training-time motion-alignment falsifiers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = ("epe_px", "bad2_pct", "mae_mm", "absrel", "dtce_mm")
DEPTH_METRICS = ("mae_mm", "absrel", "dtce_mm")
CLIPS = ("d3_k3", "d4_k3", "d5_k1")
TEST_CLIPS = tuple(
    f"d{dataset}_k{keyframe}"
    for dataset in (8, 9)
    for keyframe in range(4)
)
CONTROLS = (
    "identity_gt",
    "shuffle_gt",
    "correct_zero",
    "identity_zero",
)
RELIABILITY_METHODS = (
    "centered_zero",
    "centered_ground_truth",
    "reliability_shrinkage",
    "shuffled_reliability",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, default=Path("results"))
    parser.add_argument("--draws", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def values(path: Path) -> np.ndarray:
    with path.open() as handle:
        headline = json.load(handle)["headline"]
    return np.asarray(
        [
            headline["disparity"]["epe_px"],
            headline["disparity"]["bad2_pct"],
            headline["depth"]["mae_mm"],
            headline["depth"]["absrel"],
            headline["depth"]["dtce_mm"],
        ],
        dtype=np.float64,
    )


def load_method(root: Path, method: str) -> np.ndarray:
    if method == "direct":
        paths = [
            root / f"sav_val_long500_plain_{clip}.json"
            for clip in CLIPS
        ]
    elif method == "correct_gt":
        paths = [
            root / f"motion_aligned_train_w100_step500_{clip}.json"
            for clip in CLIPS
        ]
    else:
        paths = [
            root / f"motion_training_control_{method}_held_{clip}.json"
            for clip in CLIPS
        ]
    return np.stack([values(path) for path in paths])


def depth_values(path: Path, alignment: str) -> np.ndarray:
    with path.open() as handle:
        metrics = json.load(handle)[alignment]["metrics"]
    return np.asarray(
        [metrics[name] for name in DEPTH_METRICS],
        dtype=np.float64,
    )


def comparison(
    method: np.ndarray,
    reference: np.ndarray,
    draws: int,
    rng: np.random.Generator,
    metric_names: tuple[str, ...] = METRICS,
    groups: np.ndarray | None = None,
) -> dict:
    delta = method - reference
    if groups is None:
        indices = rng.integers(0, len(delta), size=(draws, len(delta)))
    else:
        sampled = []
        for group in np.unique(groups):
            members = np.flatnonzero(groups == group)
            sampled.append(
                rng.choice(members, (draws, len(members)), replace=True)
            )
        indices = np.concatenate(sampled, axis=1)
    samples = delta[indices].mean(axis=1)
    return {
        "reference_mean": dict(
            zip(metric_names, reference.mean(axis=0).tolist())
        ),
        "method_mean": dict(
            zip(metric_names, method.mean(axis=0).tolist())
        ),
        "paired_delta": dict(
            zip(metric_names, delta.mean(axis=0).tolist())
        ),
        "improved_clips": dict(
            zip(metric_names, (delta < 0).sum(axis=0).tolist())
        ),
        "bootstrap_95_ci": dict(
            zip(
                metric_names,
                np.percentile(samples, (2.5, 97.5), axis=0).T.tolist(),
            )
        ),
        "per_clip_delta": {
            str(index): dict(zip(metric_names, row.tolist()))
            for index, row in enumerate(delta)
        },
    }


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    methods = {
        name: load_method(args.results_dir, name)
        for name in ("direct", "correct_gt", *CONTROLS)
    }
    test = {
        "direct": np.stack(
            [
                values(
                    args.results_dir / f"sav_long500_test_seed0_{clip}.json"
                )
                for clip in TEST_CLIPS
            ]
        ),
        "correct_gt": np.stack(
            [
                values(
                    args.results_dir
                    / f"motion_aligned_train_w100_step500_{clip}.json"
                )
                for clip in TEST_CLIPS
            ]
        ),
        "correct_zero": np.stack(
            [
                values(
                    args.results_dir
                    / f"motion_training_control_correct_zero_test_{clip}.json"
                )
                for clip in TEST_CLIPS
            ]
        ),
    }
    drends = {name: [] for name in ("released", "direct", "correct_gt", "correct_zero")}
    for sequence in range(3, 15):
        suffix = f"seq{sequence:02d}.json"
        drends["released"].append(
            depth_values(
                args.results_dir / f"drends_untouched_base_{suffix}",
                "sequence_depth_alignment",
            )
        )
        for name, prefix in (
            ("direct", "drends_untouched_direct_seed0"),
            ("correct_gt", "drends_untouched_motion_train_w100"),
            (
                "correct_zero",
                "drends_untouched_motion_train_correct_zero",
            ),
        ):
            drends[name].append(
                depth_values(
                    args.results_dir / f"{prefix}_{suffix}",
                    "fixed_sequence_depth_alignment",
                )
            )
    drends = {name: np.stack(rows) for name, rows in drends.items()}
    reliability = {
        name: np.stack(
            [
                values(
                    args.results_dir
                    / f"reliability_{name}_held_{clip}.json"
                )
                for clip in CLIPS
            ]
        )
        for name in RELIABILITY_METHODS
    }
    output = {
        "protocol": {
            "seed": 0,
            "clips": list(CLIPS),
            "test": "SCARED d8/d9 k0--3; static k4 excluded",
            "external": "untouched DRENDS Seq03--14",
            "flow_axis": "correct, identity, temporally shuffled",
            "increment_axis": "ground-truth or zero",
            "selection": "all configurations fixed before evaluation",
            "draws": args.draws,
        },
        "means": {
            name: dict(zip(METRICS, matrix.mean(axis=0).tolist()))
            for name, matrix in methods.items()
        },
        "vs_direct": {
            name: comparison(
                matrix, methods["direct"], args.draws, rng
            )
            for name, matrix in methods.items()
            if name != "direct"
        },
        "correct_gt_vs_control": {
            name: comparison(
                methods["correct_gt"], methods[name], args.draws, rng
            )
            for name in CONTROLS
        },
        "scared_test": {
            f"correct_zero_vs_{reference}": comparison(
                test["correct_zero"],
                test[reference],
                args.draws,
                rng,
                groups=np.asarray([8] * 4 + [9] * 4),
            )
            for reference in ("direct", "correct_gt")
        },
        "untouched_drends": {
            f"correct_zero_vs_{reference}": comparison(
                drends["correct_zero"],
                drends[reference],
                args.draws,
                rng,
                DEPTH_METRICS,
            )
            for reference in ("direct", "correct_gt", "released")
        },
        "reliability_shrinkage_gate": {
            "means": {
                name: dict(zip(METRICS, matrix.mean(axis=0).tolist()))
                for name, matrix in reliability.items()
            },
            "proposed_vs": {
                reference: comparison(
                    reliability["reliability_shrinkage"],
                    reliability[reference],
                    args.draws,
                    rng,
                )
                for reference in (
                    "centered_zero",
                    "centered_ground_truth",
                    "shuffled_reliability",
                )
            },
        },
    }
    rendered = json.dumps(output, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
