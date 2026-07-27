"""Enforce the preregistered held-out gate for transport distillation.

The candidate is selected only on SCARED d3k3/d4k3/d5k1. Dataset 8/9 is
deliberately absent: a failed held-out candidate must not touch the final
video test set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = ("epe_px", "bad2_pct", "mae_mm", "absrel", "dtce_mm")
PRIMARY = ("epe_px", "mae_mm", "dtce_mm")
CLIPS = ("d3_k3", "d4_k3", "d5_k1")
METHODS = ("direct", "offline_teacher", "correct", "identity", "shuffled", "raw")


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


def result_path(root: Path, method: str, clip: str) -> Path:
    if method == "direct":
        return root / f"sav_val_long500_plain_{clip}.json"
    if method == "offline_teacher":
        return root / f"motion_filter_adapted_flow_val_{clip}.json"
    return root / f"pmtd_{method}_held_{clip}.json"


def comparison(
    candidate: np.ndarray,
    reference: np.ndarray,
    draws: int,
    rng: np.random.Generator,
) -> dict:
    delta = candidate - reference
    indices = rng.integers(0, len(delta), size=(draws, len(delta)))
    samples = delta[indices].mean(axis=1)
    return {
        "reference_mean": dict(zip(METRICS, reference.mean(axis=0).tolist())),
        "candidate_mean": dict(zip(METRICS, candidate.mean(axis=0).tolist())),
        "paired_delta": dict(zip(METRICS, delta.mean(axis=0).tolist())),
        "improved_clips": dict(
            zip(METRICS, (delta < 0).sum(axis=0).astype(int).tolist())
        ),
        "bootstrap_95_ci": dict(
            zip(
                METRICS,
                np.percentile(samples, (2.5, 97.5), axis=0).T.tolist(),
            )
        ),
        "per_clip_delta": {
            clip: dict(zip(METRICS, row.tolist()))
            for clip, row in zip(CLIPS, delta)
        },
    }


def metric_map(row: np.ndarray) -> dict[str, float]:
    return dict(zip(METRICS, row.tolist()))


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    methods = {
        method: np.stack(
            [
                values(result_path(args.results_dir, method, clip))
                for clip in CLIPS
            ]
        )
        for method in METHODS
    }
    means = {name: matrix.mean(axis=0) for name, matrix in methods.items()}
    correct = methods["correct"]
    direct = methods["direct"]
    offline = methods["offline_teacher"]
    identity = methods["identity"]
    shuffled = methods["shuffled"]

    correct_vs_direct = comparison(correct, direct, args.draws, rng)
    correct_vs_offline = comparison(correct, offline, args.draws, rng)
    correct_vs_identity = comparison(correct, identity, args.draws, rng)
    correct_vs_shuffled = comparison(correct, shuffled, args.draws, rng)
    correct_vs_raw = comparison(correct, methods["raw"], args.draws, rng)

    primary_indices = [METRICS.index(metric) for metric in PRIMARY]
    direct_gain = means["direct"] - means["correct"]
    offline_gain = means["direct"] - means["offline_teacher"]
    recovery = np.divide(
        direct_gain,
        offline_gain,
        out=np.full_like(direct_gain, np.nan),
        where=offline_gain > 0,
    )

    gate_1_metrics = {
        metric: bool(
            means["correct"][index] < means["direct"][index]
            and np.sum(correct[:, index] < direct[:, index]) >= 2
        )
        for metric, index in zip(PRIMARY, primary_indices)
    }
    gate_2_metrics = {
        metric: bool(recovery[index] >= 0.5)
        for metric, index in zip(PRIMARY, primary_indices)
    }
    gate_3_metrics = {
        metric: bool(means["correct"][index] < means["shuffled"][index])
        for metric, index in zip(PRIMARY, primary_indices)
    }

    identity_dtce_gain = (
        means["direct"][METRICS.index("dtce_mm")]
        - means["identity"][METRICS.index("dtce_mm")]
    )
    correct_dtce_gain = (
        means["direct"][METRICS.index("dtce_mm")]
        - means["correct"][METRICS.index("dtce_mm")]
    )
    retained_identity_gain = (
        correct_dtce_gain / identity_dtce_gain
        if identity_dtce_gain > 0
        else float("nan")
    )
    gate_4 = {
        "correct_epe_better_than_identity": bool(
            means["correct"][METRICS.index("epe_px")]
            < means["identity"][METRICS.index("epe_px")]
        ),
        "correct_mae_better_than_identity": bool(
            means["correct"][METRICS.index("mae_mm")]
            < means["identity"][METRICS.index("mae_mm")]
        ),
        "identity_dtce_gain_retained": float(retained_identity_gain),
        "retains_at_least_80_percent": bool(retained_identity_gain >= 0.8),
    }
    gate_4_pass = all(
        value for key, value in gate_4.items() if key != "identity_dtce_gain_retained"
    )

    gate_passes = {
        "improves_direct_on_primary_metrics_and_at_least_2_of_3_clips": all(
            gate_1_metrics.values()
        ),
        "recovers_at_least_half_of_offline_gain": all(gate_2_metrics.values()),
        "beats_shuffled_on_all_primary_metrics": all(gate_3_metrics.values()),
        "beats_identity_spatially_and_retains_temporal_gain": gate_4_pass,
    }
    failed_gates = [name for name, passed in gate_passes.items() if not passed]
    output = {
        "protocol": {
            "selection_clips": list(CLIPS),
            "seed": 0,
            "draws": args.draws,
            "final_test_accessed": False,
            "final_test_protocol_if_a_future_candidate_passes": (
                "SCARED d8/d9 k0--3 only; static k4 excluded"
            ),
        },
        "means": {name: metric_map(row) for name, row in means.items()},
        "comparisons": {
            "correct_vs_direct": correct_vs_direct,
            "correct_vs_offline_teacher": correct_vs_offline,
            "correct_vs_identity": correct_vs_identity,
            "correct_vs_shuffled": correct_vs_shuffled,
            "correct_vs_raw": correct_vs_raw,
        },
        "offline_gain_recovery": metric_map(recovery),
        "gates": {
            "gate_1_details": gate_1_metrics,
            "gate_2_details": gate_2_metrics,
            "gate_3_details": gate_3_metrics,
            "gate_4_details": gate_4,
            "passes": gate_passes,
            "failed": failed_gates,
            "claim_supported": not failed_gates,
        },
        "decision": (
            "REJECT: correct transport distillation is not causally supported; "
            "do not evaluate this candidate on d8/d9."
            if failed_gates
            else "PASS: candidate may advance to the locked final-video protocol."
        ),
    }
    rendered = json.dumps(output, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
