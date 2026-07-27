"""Analyze falsification controls for low-frequency residual projection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


SCARED_CLIPS = tuple(
    (dataset, keyframe)
    for dataset in (8, 9)
    for keyframe in range(4)
)
DRENDS_SEQUENCES = (0, 1, 2)
METHODS = (
    "base",
    "base_gauss5",
    "direct",
    "blend050",
    "adapted_gauss5",
    "residual_ema050",
    "residual_gauss5",
)
SCARED_METRICS = {
    "epe_px": ("headline", "disparity", "epe_px"),
    "bad2_pct": ("headline", "disparity", "bad2_pct"),
    "mae_mm": ("headline", "depth", "mae_mm"),
    "absrel": ("headline", "depth", "absrel"),
    "dtce_mm": ("headline", "depth", "dtce_mm"),
}
DRENDS_METRICS = {
    "raw_mae_mm": ("metrics", "mae_mm"),
    "raw_absrel": ("metrics", "absrel"),
    "raw_dtce_mm": ("metrics", "dtce_mm"),
    "common_mae_mm": (
        "fixed_sequence_depth_alignment",
        "metrics",
        "mae_mm",
    ),
    "common_absrel": (
        "fixed_sequence_depth_alignment",
        "metrics",
        "absrel",
    ),
    "common_dtce_mm": (
        "fixed_sequence_depth_alignment",
        "metrics",
        "dtce_mm",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, default=Path("results"))
    parser.add_argument("--draws", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def nested(record: dict, keys: tuple[str, ...]) -> float:
    for key in keys:
        record = record[key]
    return float(record)


def load(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def scared_path(
    root: Path,
    method: str,
    seed: int,
    dataset: int,
    keyframe: int,
) -> Path:
    clip = f"d{dataset}_k{keyframe}"
    if method == "base":
        return root / f"sav_exact_scared_{clip}.json"
    if method == "base_gauss5":
        return root / f"lfrp_controls_scared_base_gauss5_{clip}.json"
    if method == "direct":
        prefix = (
            f"sav_long500_test_seed{seed}"
            if seed < 2
            else f"sav_long500_extra_seed{seed}_test"
        )
        return root / f"{prefix}_{clip}.json"
    if method == "residual_gauss5":
        prefix = (
            f"sav_ptc_filter_test_seed{seed}_gauss5"
            if seed < 2
            else f"sav_lfrp_extra_seed{seed}_test"
        )
        return root / f"{prefix}_{clip}.json"
    return root / f"lfrp_controls_scared_{method}_seed{seed}_{clip}.json"


def drends_path(
    root: Path,
    method: str,
    seed: int,
    sequence: int,
) -> Path:
    sequence_id = f"seq{sequence:02d}"
    if method == "base":
        return root / f"sav_drends_{sequence_id}.json"
    if method == "base_gauss5":
        return root / f"lfrp_controls_drends_base_gauss5_{sequence_id}.json"
    if method == "direct":
        prefix = (
            f"sav_direct_drends_seed{seed}_common_gauge"
            if seed < 2
            else f"sav_direct_drends_extra_seed{seed}"
        )
        return root / f"{prefix}_{sequence_id}.json"
    if method == "residual_gauss5":
        prefix = (
            f"sav_lfrp_drends_seed{seed}"
            if seed < 2
            else f"sav_lfrp_drends_extra_seed{seed}"
        )
        return root / f"{prefix}_{sequence_id}.json"
    return root / f"lfrp_controls_drends_{method}_seed{seed}_{sequence_id}.json"


def read_values(
    paths: list[Path],
    metrics: dict[str, tuple[str, ...]],
    base_common_gauge: bool = False,
) -> np.ndarray:
    rows = []
    for path in paths:
        record = load(path)
        row = []
        for name, keys in metrics.items():
            if base_common_gauge and name.startswith("common_"):
                keys = ("sequence_depth_alignment", "metrics", keys[-1])
            row.append(nested(record, keys))
        rows.append(row)
    return np.asarray(rows, dtype=np.float64)


def bootstrap_indices(
    groups: np.ndarray,
    rng: np.random.Generator,
    draws: int,
) -> np.ndarray:
    sampled = []
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        sampled.append(rng.choice(indices, (draws, len(indices)), replace=True))
    return np.concatenate(sampled, axis=1)


def paired_summary(
    values: np.ndarray,
    reference: np.ndarray,
    clip_indices: np.ndarray,
    rng: np.random.Generator,
) -> dict:
    delta = values - reference
    draws = len(clip_indices)
    seed_indices = rng.integers(
        0, len(delta), size=(draws, len(delta))
    )
    samples = delta[
        seed_indices[:, :, None], clip_indices[:, None, :]
    ].mean(axis=(1, 2))
    per_seed = delta.mean(axis=1)
    return {
        "mean": float(values.mean()),
        "seed_std": float(values.mean(axis=1).std(ddof=1)),
        "paired_delta": float(delta.mean()),
        "per_seed_delta": per_seed.tolist(),
        "improved_seeds": int(np.sum(per_seed < 0.0)),
        "improved_seed_clip_pairs": int(np.sum(delta < 0.0)),
        "num_seed_clip_pairs": int(delta.size),
        "bootstrap_95_ci": np.percentile(
            samples, (2.5, 97.5)
        ).tolist(),
        "bootstrap_probability_improvement": float(
            np.mean(samples < 0.0)
        ),
    }


def analyze_domain(
    values: dict[str, np.ndarray],
    metric_names: tuple[str, ...],
    groups: np.ndarray,
    rng: np.random.Generator,
    draws: int,
) -> dict:
    clip_indices = bootstrap_indices(groups, rng, draws)
    output = {}
    for method, method_values in values.items():
        output[method] = {}
        for column, metric in enumerate(metric_names):
            references = {}
            if method != "base":
                references["vs_base"] = values["base"][:, :, column]
            if method not in ("base", "direct"):
                references["vs_direct"] = values["direct"][:, :, column]
            output[method][metric] = {
                name: paired_summary(
                    method_values[:, :, column],
                    reference,
                    clip_indices,
                    rng,
                )
                for name, reference in references.items()
            }
            if not references:
                seed_means = method_values[:, :, column].mean(axis=1)
                output[method][metric] = {
                    "mean": float(seed_means.mean()),
                    "seed_std": float(seed_means.std(ddof=1)),
                }
    return output


def main() -> None:
    args = parse_args()
    seeds = range(5)
    scared = {
        method: np.stack(
            [
                read_values(
                    [
                        scared_path(
                            args.results_dir,
                            method,
                            seed,
                            dataset,
                            keyframe,
                        )
                        for dataset, keyframe in SCARED_CLIPS
                    ],
                    SCARED_METRICS,
                )
                for seed in seeds
            ]
        )
        for method in METHODS
    }
    drends = {
        method: np.stack(
            [
                read_values(
                    [
                        drends_path(
                            args.results_dir, method, seed, sequence
                        )
                        for sequence in DRENDS_SEQUENCES
                    ],
                    DRENDS_METRICS,
                    base_common_gauge=(method == "base"),
                )
                for seed in seeds
            ]
        )
        for method in METHODS
    }
    rng = np.random.default_rng(args.seed)
    output = {
        "protocol": {
            "seeds": list(seeds),
            "draws": args.draws,
            "lower_is_better": True,
            "scared_videos": "d8/d9 k0--3; static k4 excluded",
            "drends_sequences": "Seq00--02 Colon illumination series",
            "gaussian": "centered size 5, sigma 1; two-frame latency",
            "ema": "causal residual EMA, decay 0.5",
        },
        "scared": analyze_domain(
            scared,
            tuple(SCARED_METRICS),
            np.asarray([dataset for dataset, _ in SCARED_CLIPS]),
            rng,
            args.draws,
        ),
        "drends": analyze_domain(
            drends,
            tuple(DRENDS_METRICS),
            np.zeros(len(DRENDS_SEQUENCES), dtype=int),
            rng,
            args.draws,
        ),
    }
    rendered = json.dumps(output, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
