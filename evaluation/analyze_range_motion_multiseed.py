"""Paired multi-seed analysis for the frozen range-motion experiment."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np


METRICS = {
    "epe_px": ("headline", "disparity", "epe_px"),
    "bad2_pct": ("headline", "disparity", "bad2_pct"),
    "mae_mm": ("headline", "depth", "mae_mm"),
    "absrel": ("headline", "depth", "absrel"),
    "dtce_mm": ("headline", "depth", "dtce_mm"),
}
SPLITS = {
    "validation": ((3, 3), (4, 3), (5, 1)),
    "test": tuple(
        (dataset, keyframe)
        for dataset in (8, 9)
        for keyframe in range(4)
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("predictions/range_motion_multiseed"),
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=list(range(5))
    )
    parser.add_argument("--draws", type=int, default=100_000)
    parser.add_argument("--bootstrap_seed", type=int, default=20260728)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def nested(record: dict, path: tuple[str, ...]) -> float:
    for key in path:
        record = record[key]
    return float(record)


def load_split(
    root: Path,
    kind: str,
    seed: int,
    split: str,
    clips: tuple[tuple[int, int], ...],
) -> np.ndarray:
    rows = []
    split_dir = "val" if split == "validation" else split
    for dataset, keyframe in clips:
        path = root / f"{kind}_s{seed}" / split_dir / (
            f"d{dataset}_k{keyframe}.json"
        )
        with path.open() as handle:
            record = json.load(handle)
        rows.append([nested(record, metric_path) for metric_path in METRICS.values()])
    return np.asarray(rows, dtype=np.float64)


def stratified_clip_indices(
    clips: tuple[tuple[int, int], ...],
    rng: np.random.Generator,
    draws: int,
) -> np.ndarray:
    groups = np.asarray([dataset for dataset, _ in clips])
    sampled = []
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        sampled.append(rng.choice(indices, (draws, len(indices)), replace=True))
    return np.concatenate(sampled, axis=1)


def sign_flip_pvalue(delta: np.ndarray) -> float:
    observed = float(delta.mean())
    randomized = [
        np.mean(delta * np.asarray(signs))
        for signs in itertools.product((-1.0, 1.0), repeat=len(delta))
    ]
    return float(np.mean(np.asarray(randomized) <= observed + 1e-15))


def summarize_metric(
    direct: np.ndarray,
    method: np.ndarray,
    clip_indices: np.ndarray,
    rng: np.random.Generator,
) -> dict:
    delta = method - direct
    per_seed_direct = direct.mean(axis=1)
    per_seed_method = method.mean(axis=1)
    per_seed_delta = delta.mean(axis=1)
    draws, num_clips = clip_indices.shape
    seed_indices = rng.integers(
        0, len(delta), size=(draws, len(delta))
    )
    samples = delta[
        seed_indices[:, :, None], clip_indices[:, None, :]
    ].mean(axis=(1, 2))
    ci = np.percentile(samples, (2.5, 97.5))
    return {
        "direct_mean": float(per_seed_direct.mean()),
        "direct_seed_std": float(per_seed_direct.std(ddof=1)),
        "method_mean": float(per_seed_method.mean()),
        "method_seed_std": float(per_seed_method.std(ddof=1)),
        "paired_delta": float(per_seed_delta.mean()),
        "relative_delta_pct": float(
            100.0 * per_seed_delta.mean() / per_seed_direct.mean()
        ),
        "per_seed_direct": per_seed_direct.tolist(),
        "per_seed_method": per_seed_method.tolist(),
        "per_seed_delta": per_seed_delta.tolist(),
        "improved_seeds": int(np.sum(per_seed_delta < 0.0)),
        "num_seeds": int(len(delta)),
        "improved_seed_clip_pairs": int(np.sum(delta < 0.0)),
        "num_seed_clip_pairs": int(delta.size),
        "hierarchical_bootstrap_95_ci": ci.tolist(),
        "bootstrap_probability_improvement": float(np.mean(samples < 0.0)),
        "descriptive_seed_sign_flip_p": sign_flip_pvalue(per_seed_delta),
        "num_bootstrap_clips": int(num_clips),
    }


def analyze_split(
    root: Path,
    seeds: list[int],
    split: str,
    clips: tuple[tuple[int, int], ...],
    rng: np.random.Generator,
    draws: int,
) -> dict:
    direct = np.stack(
        [load_split(root, "direct", seed, split, clips) for seed in seeds]
    )
    method = np.stack(
        [load_split(root, "method", seed, split, clips) for seed in seeds]
    )
    clip_indices = stratified_clip_indices(clips, rng, draws)
    metrics = {
        name: summarize_metric(
            direct[:, :, column],
            method[:, :, column],
            clip_indices,
            rng,
        )
        for column, name in enumerate(METRICS)
    }
    per_clip = {}
    for clip_index, (dataset, keyframe) in enumerate(clips):
        key = f"d{dataset}_k{keyframe}"
        per_clip[key] = {
            name: {
                "direct_mean": float(direct[:, clip_index, column].mean()),
                "method_mean": float(method[:, clip_index, column].mean()),
                "paired_delta": float(
                    (method[:, clip_index, column] - direct[:, clip_index, column]).mean()
                ),
                "improved_seeds": int(
                    np.sum(
                        method[:, clip_index, column]
                        < direct[:, clip_index, column]
                    )
                ),
            }
            for column, name in enumerate(METRICS)
        }
    return {"metrics": metrics, "per_clip": per_clip}


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.bootstrap_seed)
    output = {
        "protocol": {
            "seeds": args.seeds,
            "draws": args.draws,
            "bootstrap_seed": args.bootstrap_seed,
            "lower_is_better": True,
            "resampling": (
                "Matched adaptation seeds and keyframes; keyframes are "
                "resampled within each SCARED dataset."
            ),
            "video_exclusion": "d8k4 and d9k4 are static and excluded.",
        },
        "splits": {
            split: analyze_split(
                args.root, args.seeds, split, clips, rng, args.draws
            )
            for split, clips in SPLITS.items()
        },
    }
    rendered = json.dumps(output, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
