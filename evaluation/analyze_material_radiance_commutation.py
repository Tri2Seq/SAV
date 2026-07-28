"""Evaluate held or test results for radiance commutation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


HELD_CLIPS = ("d3_k3", "d4_k3", "d5_k1")
TEST_CLIPS = tuple(
    f"d{dataset}_k{keyframe}"
    for dataset in (8, 9)
    for keyframe in range(4)
)
METHODS = ("paired_clean", "augmentation", "correct", "shuffled")
METRICS = ("epe_px", "bad2_pct", "mae_mm", "absrel", "dtce_mm")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, default=Path("results"))
    parser.add_argument("--split", choices=("held", "test"), default="held")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/material_radiance_held_analysis.json"),
    )
    return parser.parse_args()


def metrics(path: Path) -> np.ndarray:
    record = json.loads(path.read_text())["headline"]
    return np.asarray(
        [
            record["disparity"]["epe_px"],
            record["disparity"]["bad2_pct"],
            record["depth"]["mae_mm"],
            record["depth"]["absrel"],
            record["depth"]["dtce_mm"],
        ]
    )


def comparison(
    method: np.ndarray,
    reference: np.ndarray,
    clips: tuple[str, ...],
) -> dict:
    delta = method - reference
    return {
        "paired_delta": dict(zip(METRICS, delta.mean(axis=0).tolist())),
        "improved_clips": dict(
            zip(METRICS, (delta < 0).sum(axis=0).tolist())
        ),
        "per_clip_delta": {
            clip: dict(zip(METRICS, row.tolist()))
            for clip, row in zip(clips, delta)
        },
    }


def main() -> None:
    args = parse_args()
    clips = HELD_CLIPS if args.split == "held" else TEST_CLIPS
    values = {
        method: np.stack(
            [
                metrics(
                    args.results_dir
                    / f"material_radiance_{method}_{args.split}_{clip}.json"
                )
                for clip in clips
            ]
        )
        for method in METHODS
    }
    means = {
        method: dict(zip(METRICS, matrix.mean(axis=0).tolist()))
        for method, matrix in values.items()
    }
    correct = values["correct"]
    paired = values["paired_clean"]
    augmentation = values["augmentation"]
    shuffled = values["shuffled"]
    correct_vs_paired = comparison(correct, paired, clips)
    correct_vs_augmentation = comparison(correct, augmentation, clips)
    correct_vs_shuffled = comparison(correct, shuffled, clips)
    epe_improvement = (
        means["paired_clean"]["epe_px"] - means["correct"]["epe_px"]
    ) / means["paired_clean"]["epe_px"]
    gates = {
        "epe_improves_at_least_2_percent": epe_improvement >= 0.02,
        "epe_bad2_mae_absrel_improve_and_dtce_not_worse": bool(
            np.all(correct.mean(axis=0) <= paired.mean(axis=0))
        ),
        "epe_and_mae_beat_augmentation": bool(
            np.all(correct.mean(axis=0)[[0, 2]]
                   < augmentation.mean(axis=0)[[0, 2]])
        ),
        "epe_mae_dtce_beat_shuffled": bool(
            np.all(correct.mean(axis=0)[[0, 2, 4]]
                   < shuffled.mean(axis=0)[[0, 2, 4]])
        ),
        "epe_and_mae_improve_on_a_majority_of_clips": bool(
            np.all(
                (correct < paired).sum(axis=0)[[0, 2]]
                >= len(clips) // 2 + 1
            )
        ),
    }
    output = {
        "protocol": {
            "selection": args.split,
            "clips": list(clips),
            "checkpoint": 500,
            "seed": 0,
            "metrics": list(METRICS),
            "static_test_keyframe_4": "excluded and not accessed",
        },
        "means": means,
        "correct_vs_paired_clean": correct_vs_paired,
        "correct_vs_augmentation": correct_vs_augmentation,
        "correct_vs_shuffled": correct_vs_shuffled,
        "relative_epe_improvement": epe_improvement,
        "primary_gates": gates,
        "primary_gate_pass": all(gates.values()),
    }
    rendered = json.dumps(output, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
