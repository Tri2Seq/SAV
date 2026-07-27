"""Enforce the held-only oracle gate for frozen-base transport residuals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = ("epe_px", "bad2_pct", "mae_mm", "absrel", "dtce_mm")
CLIPS = ("d3_k3", "d4_k3", "d5_k1")
METHODS = ("raw", "correct", "identity", "temporal_shuffle")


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
    if method == "raw":
        return root / f"pmtd_raw_held_{clip}.json"
    return root / f"frozen_transport_oracle_{method}_held_{clip}.json"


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
    metric_index = {name: index for index, name in enumerate(METRICS)}
    correct = methods["correct"]
    raw = methods["raw"]

    improves_raw = {
        metric: bool(
            means["correct"][metric_index[metric]]
            < means["raw"][metric_index[metric]]
        )
        for metric in ("epe_px", "mae_mm", "dtce_mm")
    }
    spatial_clip_gate = {
        metric: bool(
            np.sum(
                correct[:, metric_index[metric]]
                < raw[:, metric_index[metric]]
            )
            >= 2
        )
        for metric in ("epe_px", "mae_mm")
    }
    beats_controls = {
        control: {
            metric: bool(
                means["correct"][metric_index[metric]]
                < means[control][metric_index[metric]]
            )
            for metric in ("epe_px", "mae_mm")
        }
        for control in ("identity", "temporal_shuffle")
    }
    gate_passes = {
        "improves_raw_epe_mae_dtce": all(improves_raw.values()),
        "improves_raw_epe_mae_on_at_least_2_of_3_clips": all(
            spatial_clip_gate.values()
        ),
        "beats_identity_epe_mae": all(beats_controls["identity"].values()),
        "beats_shuffled_epe_mae": all(
            beats_controls["temporal_shuffle"].values()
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
            for reference in ("raw", "identity", "temporal_shuffle")
        },
        "gates": {
            "improves_raw_details": improves_raw,
            "spatial_clip_details": spatial_clip_gate,
            "control_details": beats_controls,
            "passes": gate_passes,
            "failed": failed,
            "claim_supported": not failed,
        },
        "decision": (
            "REJECT: oracle fails causal controls; do not train the adapter "
            "or evaluate d8/d9."
            if failed
            else "PASS: train the preregistered four adapter controls."
        ),
    }
    rendered = json.dumps(output, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
