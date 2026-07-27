"""Analyze correct-flow controls on untouched DRENDS sequences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = ("mae_mm", "absrel", "dtce_mm")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, default=Path("results"))
    parser.add_argument("--draws", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def values(path: Path, alignment: str) -> np.ndarray:
    with path.open() as handle:
        record = json.load(handle)
    metrics = record[alignment]["metrics"]
    return np.asarray([metrics[key] for key in METRICS], dtype=np.float64)


def source_matrix(root: Path, source: str) -> dict[str, np.ndarray]:
    methods = {name: [] for name in ("raw", "identity", "correct", "shuffle")}
    for sequence in range(3, 15):
        suffix = f"seq{sequence:02d}.json"
        if source == "base":
            methods["raw"].append(
                values(
                    root / f"drends_untouched_base_{suffix}",
                    "sequence_depth_alignment",
                )
            )
            prefix = "drends_untouched_base"
            correct = root / f"{prefix}_motion_{suffix}"
        else:
            methods["raw"].append(
                values(
                    root / f"drends_untouched_direct_seed0_{suffix}",
                    "fixed_sequence_depth_alignment",
                )
            )
            prefix = "drends_untouched_direct_seed0"
            correct = root / f"drends_untouched_motion_seed0_{suffix}"
        methods["identity"].append(
            values(
                root / f"{prefix}_identity_{suffix}",
                "fixed_sequence_depth_alignment",
            )
        )
        methods["correct"].append(
            values(correct, "fixed_sequence_depth_alignment")
        )
        methods["shuffle"].append(
            values(
                root / f"{prefix}_shuffle_{suffix}",
                "fixed_sequence_depth_alignment",
            )
        )
    return {name: np.stack(rows) for name, rows in methods.items()}


def comparison(
    method: np.ndarray,
    reference: np.ndarray,
    draws: int,
    rng: np.random.Generator,
) -> dict:
    delta = method - reference
    indices = rng.integers(0, len(delta), size=(draws, len(delta)))
    samples = delta[indices].mean(axis=1)
    return {
        "paired_delta": dict(zip(METRICS, delta.mean(axis=0).tolist())),
        "improved_sequences": dict(
            zip(METRICS, (delta < 0).sum(axis=0).tolist())
        ),
        "bootstrap_95_ci": dict(
            zip(
                METRICS,
                np.percentile(samples, (2.5, 97.5), axis=0).T.tolist(),
            )
        ),
    }


def analyze_source(
    methods: dict[str, np.ndarray],
    draws: int,
    rng: np.random.Generator,
) -> dict:
    output = {
        "means": {
            name: dict(zip(METRICS, matrix.mean(axis=0).tolist()))
            for name, matrix in methods.items()
        }
    }
    for reference in ("raw", "identity", "shuffle"):
        output[f"correct_vs_{reference}"] = comparison(
            methods["correct"], methods[reference], draws, rng
        )
    return output


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    output = {
        "protocol": {
            "dataset": "untouched DRENDS Seq03--14",
            "methods": "raw, identity flow, correct RAFT flow, shuffled RAFT flow",
            "alignment": "released-SAV common affine gauge per sequence",
            "draws": args.draws,
        },
        "released_sav": analyze_source(
            source_matrix(args.results_dir, "base"),
            args.draws,
            rng,
        ),
        "adapted_sav": analyze_source(
            source_matrix(args.results_dir, "direct"),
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
