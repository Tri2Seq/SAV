"""Summarize the training-time motion-aligned increment experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = ("epe_px", "bad2_pct", "mae_mm", "absrel", "dtce_mm")
DEPTH_METRICS = ("mae_mm", "absrel", "dtce_mm")
HELD_CLIPS = ("d3_k3", "d4_k3", "d5_k1")
WEIGHTS = ("010", "025", "050", "100")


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


def depth_values(path: Path, alignment: str) -> np.ndarray:
    with path.open() as handle:
        metrics = json.load(handle)[alignment]["metrics"]
    return np.asarray(
        [
            metrics["mae_mm"],
            metrics["absrel"],
            metrics["dtce_mm"],
        ],
        dtype=np.float64,
    )


def summarize(
    method: np.ndarray,
    reference: np.ndarray,
    draws: int,
    rng: np.random.Generator,
    metric_names: tuple[str, ...] = METRICS,
) -> dict:
    delta = method - reference
    indices = rng.integers(0, len(delta), size=(draws, len(delta)))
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
        "num_clips": len(delta),
        "bootstrap_95_ci": dict(
            zip(
                metric_names,
                np.percentile(samples, (2.5, 97.5), axis=0).T.tolist(),
            )
        ),
    }


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    held_reference = np.stack(
        [
            values(args.results_dir / f"sav_val_long500_plain_{clip}.json")
            for clip in HELD_CLIPS
        ]
    )
    held = {}
    for weight in WEIGHTS:
        method = np.stack(
            [
                values(
                    args.results_dir
                    / f"motion_aligned_train_w{weight}_step500_{clip}.json"
                )
                for clip in HELD_CLIPS
            ]
        )
        held[weight] = summarize(
            method, held_reference, args.draws, rng
        )

    test_reference = []
    test_method = []
    test_system = []
    dataset_ids = []
    for dataset in (8, 9):
        for keyframe in range(4):
            clip = f"d{dataset}_k{keyframe}"
            test_reference.append(
                values(
                    args.results_dir
                    / f"sav_long500_test_seed0_{clip}.json"
                )
            )
            test_method.append(
                values(
                    args.results_dir
                    / f"motion_aligned_train_w100_step500_{clip}.json"
                )
            )
            test_system.append(
                values(
                    args.results_dir
                    / f"motion_aligned_system_w100_filter_{clip}.json"
                )
            )
            dataset_ids.append(dataset)
    test_reference = np.stack(test_reference)
    test_method = np.stack(test_method)
    test_system = np.stack(test_system)
    drends_base = []
    drends_direct = []
    drends_method = []
    for sequence in range(3, 15):
        suffix = f"seq{sequence:02d}.json"
        drends_base.append(
            depth_values(
                args.results_dir / f"drends_untouched_base_{suffix}",
                "sequence_depth_alignment",
            )
        )
        drends_direct.append(
            depth_values(
                args.results_dir
                / f"drends_untouched_direct_seed0_{suffix}",
                "fixed_sequence_depth_alignment",
            )
        )
        drends_method.append(
            depth_values(
                args.results_dir
                / f"drends_untouched_motion_train_w100_{suffix}",
                "fixed_sequence_depth_alignment",
            )
        )
    drends_base = np.stack(drends_base)
    drends_direct = np.stack(drends_direct)
    drends_method = np.stack(drends_method)
    output = {
        "protocol": {
            "train": "EndoDAV SCARED datasets 1--7",
            "held": list(HELD_CLIPS),
            "test": "SCARED dataset 8/9 k0--3; static k4 excluded",
            "selection": "single seed; weight selected only on held clips",
        },
        "held_weight_sweep": held,
        "frozen_test": summarize(
            test_method, test_reference, args.draws, rng
        ),
        "frozen_test_offline_system": summarize(
            test_system, test_reference, args.draws, rng
        ),
        "frozen_test_filter_increment": summarize(
            test_system, test_method, args.draws, rng
        ),
        "frozen_test_by_dataset": {
            str(dataset): summarize(
                test_method[np.asarray(dataset_ids) == dataset],
                test_reference[np.asarray(dataset_ids) == dataset],
                args.draws,
                rng,
            )
            for dataset in (8, 9)
        },
        "untouched_drends_vs_direct": summarize(
            drends_method,
            drends_direct,
            args.draws,
            rng,
            DEPTH_METRICS,
        ),
        "untouched_drends_vs_released": summarize(
            drends_method,
            drends_base,
            args.draws,
            rng,
            DEPTH_METRICS,
        ),
    }
    rendered = json.dumps(output, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
