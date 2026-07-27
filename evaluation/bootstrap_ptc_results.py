"""Paired cluster statistics for the frozen PTC experiments.

Frames from one keyframe/sequence are correlated, so the resampling unit is a
SCARED keyframe or a DRENDS sequence rather than a video frame.  SCARED
bootstrap samples are stratified by dataset (four keyframes from each of d8 and
d9).  The exact sign-flip result is descriptive because keyframes within one
dataset are not guaranteed to be independent.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np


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
    "aligned_mae_mm": ("sequence_depth_alignment", "metrics", "mae_mm"),
    "aligned_absrel": ("sequence_depth_alignment", "metrics", "absrel"),
    "aligned_dtce_mm": ("sequence_depth_alignment", "metrics", "dtce_mm"),
}


def nested(record, path):
    for key in path:
        record = record[key]
    return float(record)


def load(path):
    with path.open() as handle:
        return json.load(handle)


def sign_flip_pvalue(delta):
    """Exact one-sided randomization p-value for a negative mean delta."""
    observed = float(np.mean(delta))
    means = [
        np.mean(delta * np.asarray(signs))
        for signs in itertools.product((-1.0, 1.0), repeat=len(delta))
    ]
    return float(np.mean(np.asarray(means) <= observed + 1e-15))


def bootstrap_indices(groups, rng, draws):
    sampled_groups = []
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        sampled_groups.append(
            rng.choice(indices, (draws, len(indices)), replace=True)
        )
    return np.concatenate(sampled_groups, axis=1)


def summarize(base, method, sampled_indices):
    delta = method - base
    samples = np.mean(delta[sampled_indices], axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return {
        "base_mean": float(np.mean(base)),
        "method_mean": float(np.mean(method)),
        "paired_delta": float(np.mean(delta)),
        "bootstrap_95_ci": [float(low), float(high)],
        "bootstrap_probability_improvement": float(np.mean(samples < 0.0)),
        "descriptive_exact_sign_flip_p": sign_flip_pvalue(delta),
        "improved_clusters": int(np.sum(delta < 0.0)),
        "num_clusters": int(len(delta)),
    }


def collect_scared(root, prefix, metrics):
    rows = []
    groups = []
    for dataset in (8, 9):
        for keyframe in range(4):
            rows.append(
                [
                    nested(
                        load(root / f"{prefix}_d{dataset}_k{keyframe}.json"),
                        path,
                    )
                    for path in metrics.values()
                ]
            )
            groups.append(dataset)
    return np.asarray(rows), np.asarray(groups)


def collect_drends(root, prefix, metrics):
    rows = []
    for sequence in range(3):
        record = load(root / f"{prefix}_seq{sequence:02d}.json")
        rows.append([nested(record, path) for path in metrics.values()])
    return np.asarray(rows), np.zeros(3, dtype=int)


def compare_dataset(base, methods, metric_names, sampled_indices):
    comparisons = {}
    for method_name, values in methods.items():
        comparisons[method_name] = {
            metric: summarize(
                base[:, column], values[:, column], sampled_indices
            )
            for column, metric in enumerate(metric_names)
        }
    return comparisons


def summarize_across_seeds(
    base, methods, groups, metric_names, rng, draws
):
    """Bootstrap adaptation seeds and SCARED clips as separate uncertainty."""
    seed_indices = rng.integers(
        0, len(methods), size=(draws, len(methods))
    )
    clip_indices = bootstrap_indices(groups, rng, draws)
    summaries = {}
    for column, metric in enumerate(metric_names):
        delta = np.stack(
            [method[:, column] - base[:, column] for method in methods]
        )
        samples = delta[
            seed_indices[:, :, None], clip_indices[:, None, :]
        ].mean(axis=(1, 2))
        per_seed = delta.mean(axis=1)
        low, high = np.percentile(samples, [2.5, 97.5])
        summaries[metric] = {
            "paired_delta": float(delta.mean()),
            "bootstrap_95_ci": [float(low), float(high)],
            "bootstrap_probability_improvement": float(
                np.mean(samples < 0.0)
            ),
            "per_seed_delta": [float(value) for value in per_seed],
            "improved_seeds": int(np.sum(per_seed < 0.0)),
            "num_seeds": len(methods),
            "improved_seed_clip_pairs": int(np.sum(delta < 0.0)),
            "num_seed_clip_pairs": int(delta.size),
        }
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, default=Path("results"))
    parser.add_argument("--draws", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    scared_base, scared_groups = collect_scared(
        args.results_dir, "sav_exact_scared", SCARED_METRICS
    )
    scared_methods = {}
    direct_predictions = []
    ptc_predictions = []
    lfrp_predictions = []
    for seed in range(5):
        if seed < 2:
            direct_prefix = f"sav_long500_test_seed{seed}"
            ptc_prefix = f"sav_ft_temporal_test_seed{seed}_w100"
            lfrp_prefix = f"sav_ptc_filter_test_seed{seed}_gauss5"
        else:
            direct_prefix = f"sav_long500_extra_seed{seed}_test"
            ptc_prefix = f"sav_ptc_extra_seed{seed}_test"
            lfrp_prefix = f"sav_lfrp_extra_seed{seed}_test"
        scared_methods[f"direct_seed{seed}"], _ = collect_scared(
            args.results_dir, direct_prefix, SCARED_METRICS
        )
        scared_methods[f"ptc_seed{seed}"], _ = collect_scared(
            args.results_dir, ptc_prefix, SCARED_METRICS
        )
        scared_methods[f"lfrp_seed{seed}"], _ = collect_scared(
            args.results_dir, lfrp_prefix, SCARED_METRICS
        )
        direct_predictions.append(scared_methods[f"direct_seed{seed}"])
        ptc_predictions.append(scared_methods[f"ptc_seed{seed}"])
        lfrp_predictions.append(scared_methods[f"lfrp_seed{seed}"])

    drends_base, drends_groups = collect_drends(
        args.results_dir, "sav_drends", DRENDS_METRICS
    )
    drends_methods = {
        f"ptc_seed{seed}": collect_drends(
            args.results_dir, f"sav_ft_dc_drends_seed{seed}", DRENDS_METRICS
        )[0]
        for seed in (0, 1)
    }
    scared_indices = bootstrap_indices(
        scared_groups, rng, args.draws
    )
    drends_indices = bootstrap_indices(
        drends_groups, rng, args.draws
    )

    output = {
        "resampling": {
            "draws": args.draws,
            "seed": args.seed,
            "lower_is_better": True,
            "scared_unit": "keyframe, stratified within dataset 8 and 9",
            "drends_unit": "sequence",
            "sign_flip_caveat": (
                "Descriptive only: SCARED keyframes within a dataset may be "
                "dependent, and DRENDS has only three sequences."
            ),
        },
        "scared": compare_dataset(
            scared_base,
            scared_methods,
            list(SCARED_METRICS),
            scared_indices,
        ),
        "scared_across_adaptation_seeds": {
            "direct": summarize_across_seeds(
                scared_base,
                direct_predictions,
                scared_groups,
                list(SCARED_METRICS),
                rng,
                args.draws,
            ),
            "ptc": summarize_across_seeds(
                scared_base,
                ptc_predictions,
                scared_groups,
                list(SCARED_METRICS),
                rng,
                args.draws,
            ),
            "lfrp": summarize_across_seeds(
                scared_base,
                lfrp_predictions,
                scared_groups,
                list(SCARED_METRICS),
                rng,
                args.draws,
            ),
        },
        "drends": compare_dataset(
            drends_base,
            drends_methods,
            list(DRENDS_METRICS),
            drends_indices,
        ),
    }
    rendered = json.dumps(output, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
