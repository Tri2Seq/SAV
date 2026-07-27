"""Analyze material-point transport training over five matched seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analyze_lfrp_controls import (
    SCARED_METRICS,
    bootstrap_indices,
    paired_summary,
    read_values,
)


HELD_CLIPS = ((3, 3), (4, 3), (5, 1))
TEST_CLIPS = tuple(
    (dataset, keyframe)
    for dataset in (8, 9)
    for keyframe in range(4)
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--method",
        choices=("ground_truth", "zero"),
        default="ground_truth",
    )
    parser.add_argument("--draws", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def direct_path(
    root: Path,
    seed: int,
    split: str,
    dataset: int,
    keyframe: int,
) -> Path:
    clip = f"d{dataset}_k{keyframe}.json"
    if split == "held":
        if seed == 0:
            return root / f"sav_val_long500_plain_{clip}"
        if seed == 1:
            return root / f"sav_val_long500_plain_s1_{clip}"
        return root / f"sav_long500_extra_seed{seed}_val_{clip}"
    if seed < 2:
        return root / f"sav_long500_test_seed{seed}_{clip}"
    return root / f"sav_long500_extra_seed{seed}_test_{clip}"


def method_path(
    root: Path,
    seed: int,
    split: str,
    dataset: int,
    keyframe: int,
    method: str,
) -> Path:
    if method == "zero":
        if seed == 0:
            return root / (
                "motion_training_control_correct_zero_"
                f"{split}_d{dataset}_k{keyframe}.json"
            )
        return root / (
            f"motion_training_zero_seed{seed}_{split}_"
            f"d{dataset}_k{keyframe}.json"
        )
    if seed == 0:
        return root / (
            "motion_aligned_train_w100_step500_"
            f"d{dataset}_k{keyframe}.json"
        )
    return root / (
        f"motion_aligned_train_w100_seed{seed}_{split}_"
        f"d{dataset}_k{keyframe}.json"
    )


def load_split(
    root: Path,
    split: str,
    clips: tuple[tuple[int, int], ...],
    method_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    direct = []
    method = []
    for seed in range(5):
        direct.append(
            read_values(
                [
                    direct_path(
                        root, seed, split, dataset, keyframe
                    )
                    for dataset, keyframe in clips
                ],
                SCARED_METRICS,
            )
        )
        method.append(
            read_values(
                [
                    method_path(
                        root,
                        seed,
                        split,
                        dataset,
                        keyframe,
                        method_name,
                    )
                    for dataset, keyframe in clips
                ],
                SCARED_METRICS,
            )
        )
    return np.stack(method), np.stack(direct)


def summarize(
    method: np.ndarray,
    direct: np.ndarray,
    groups: np.ndarray,
    draws: int,
    rng: np.random.Generator,
) -> dict:
    clip_indices = bootstrap_indices(groups, rng, draws)
    output = {}
    for column, metric in enumerate(SCARED_METRICS):
        delta = method[:, :, column] - direct[:, :, column]
        output[metric] = {
            "direct_mean": float(direct[:, :, column].mean()),
            "method_mean": float(method[:, :, column].mean()),
            "direct_seed_means": direct[
                :, :, column
            ].mean(axis=1).tolist(),
            "method_seed_means": method[
                :, :, column
            ].mean(axis=1).tolist(),
            "improved_seed_means": int(
                (
                    method[:, :, column].mean(axis=1)
                    < direct[:, :, column].mean(axis=1)
                ).sum()
            ),
            "improved_seed_clips": int((delta < 0).sum()),
            "num_seed_clips": int(delta.size),
            "vs_direct": paired_summary(
                method[:, :, column],
                direct[:, :, column],
                clip_indices,
                rng,
            ),
        }
    return output


def main() -> None:
    args = parse_args()
    held_method, held_direct = load_split(
        args.results_dir, "held", HELD_CLIPS, args.method
    )
    test_method, test_direct = load_split(
        args.results_dir, "test", TEST_CLIPS, args.method
    )
    rng = np.random.default_rng(args.seed)
    output = {
        "protocol": {
            "seeds": list(range(5)),
            "training": (
                f"frozen correct-flow {args.method} increment target, "
                "weight 1.0; matched direct adaptation"
            ),
            "held": "d3k3/d4k3/d5k1",
            "test": "d8/d9 k0--3; static k4 excluded",
            "draws": args.draws,
        },
        "held": summarize(
            held_method,
            held_direct,
            np.asarray([3, 4, 5]),
            args.draws,
            rng,
        ),
        "test": summarize(
            test_method,
            test_direct,
            np.asarray([8] * 4 + [9] * 4),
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
