"""Enforce the held-only gate for the material-transport system."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = ("epe_px", "bad2_pct", "mae_mm", "absrel", "dtce_mm")
CLIPS = ("d3_k3", "d4_k3", "d5_k1")
METHODS = (
    "increment",
    "correct",
    "identity",
    "temporal_shuffle",
    "direct_correct",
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


def result_path(root: Path, method: str, clip: str) -> Path:
    if method == "increment":
        return root / f"motion_aligned_train_w100_step500_{clip}.json"
    if method == "direct_correct":
        return root / f"motion_filter_adapted_flow_val_{clip}.json"
    return root / f"material_transport_system_{method}_held_{clip}.json"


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
    index = {name: position for position, name in enumerate(METRICS)}
    correct = methods["correct"]

    primary = ("epe_px", "mae_mm", "dtce_mm")
    improves_increment = {
        metric: bool(
            means["correct"][index[metric]] < means["increment"][index[metric]]
            and np.sum(
                correct[:, index[metric]]
                < methods["increment"][:, index[metric]]
            )
            >= 2
        )
        for metric in primary
    }
    beats_shuffle = {
        metric: bool(
            means["correct"][index[metric]]
            < means["temporal_shuffle"][index[metric]]
        )
        for metric in primary
    }
    identity_spatial = {
        metric: bool(
            means["correct"][index[metric]] < means["identity"][index[metric]]
        )
        for metric in ("epe_px", "mae_mm")
    }
    identity_dtce_gain = (
        means["increment"][index["dtce_mm"]]
        - means["identity"][index["dtce_mm"]]
    )
    correct_dtce_gain = (
        means["increment"][index["dtce_mm"]]
        - means["correct"][index["dtce_mm"]]
    )
    retained_identity_gain = (
        correct_dtce_gain / identity_dtce_gain
        if identity_dtce_gain > 0
        else float("nan")
    )
    beats_direct_correct = {
        metric: bool(
            means["correct"][index[metric]]
            < means["direct_correct"][index[metric]]
        )
        for metric in primary
    }
    gate_passes = {
        "improves_increment_on_primary_and_2_of_3_clips": all(
            improves_increment.values()
        ),
        "beats_shuffled_on_primary": all(beats_shuffle.values()),
        "beats_identity_spatially": all(identity_spatial.values()),
        "retains_80_percent_of_identity_dtce_gain": bool(
            retained_identity_gain >= 0.8
        ),
        "beats_direct_plus_correct_on_primary": all(
            beats_direct_correct.values()
        ),
    }
    failed = [name for name, passed in gate_passes.items() if not passed]
    output = {
        "protocol": {
            "selection_clips": list(CLIPS),
            "seed": 0,
            "operator": (
                "radius-2 sigma-1 Gaussian mean with RAFT-small "
                "forward/backward cycle confidence"
            ),
            "final_test_accessed": False,
            "final_test_protocol_if_a_future_candidate_passes": (
                "SCARED d8/d9 k0--3 only; static k4 excluded"
            ),
        },
        "means": {
            name: dict(zip(METRICS, row.tolist()))
            for name, row in means.items()
        },
        "comparisons": {
            f"correct_vs_{reference}": comparison(
                correct, methods[reference], args.draws, rng
            )
            for reference in (
                "increment",
                "identity",
                "temporal_shuffle",
                "direct_correct",
            )
        },
        "gates": {
            "increment_details": improves_increment,
            "shuffled_details": beats_shuffle,
            "identity_spatial_details": identity_spatial,
            "identity_dtce_gain_retained": float(retained_identity_gain),
            "direct_correct_details": beats_direct_correct,
            "passes": gate_passes,
            "failed": failed,
            "claim_supported": not failed,
        },
        "decision": (
            "REJECT: composition fails causal controls; do not evaluate d8/d9."
            if failed
            else "PASS: advance the frozen composition to final video testing."
        ),
    }
    rendered = json.dumps(output, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
