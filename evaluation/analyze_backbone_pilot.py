"""Apply the preregistered accuracy and cache-dependence pilot gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = ("epe_px", "bad2_pct", "mae_mm", "absrel", "dtce_mm")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vda", type=Path, required=True)
    parser.add_argument("--ordered", type=Path, required=True)
    parser.add_argument("--no_history", type=Path, required=True)
    parser.add_argument("--singleton", type=Path, required=True)
    parser.add_argument(
        "--ordered_inference_no_history",
        type=Path,
        required=True,
    )
    parser.add_argument("--ordered_step150", type=Path)
    parser.add_argument("--vda_step150", type=Path)
    parser.add_argument(
        "--cohort",
        choices=("development", "confirmation"),
        required=True,
    )
    parser.add_argument("--bootstrap_replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def validate_compatible(results: dict[str, dict], cohort: str) -> list[str]:
    sequence_sets = {
        name: tuple(sorted(result["sequences"]))
        for name, result in results.items()
    }
    if len(set(sequence_sets.values())) != 1:
        raise ValueError(f"Mismatched sequences: {sequence_sets}")
    sequences = list(next(iter(sequence_sets.values())))
    expected_count = 3 if cohort == "development" else 10
    if len(sequences) != expected_count:
        raise ValueError(
            f"{cohort} requires {expected_count} sequences, got {sequences}"
        )
    for name, result in results.items():
        protocol = result["protocol"]
        if (
            protocol["cohort"] != cohort
            or protocol["window_size"] != 5
            or protocol["max_frames"] != 20
            or protocol["input_height"] != 256
        ):
            raise ValueError(f"Protocol mismatch for {name}: {protocol}")
    return sequences


def relative_gain(reference: float, candidate: float) -> float:
    return 100 * (reference - candidate) / reference


def paired_bootstrap(
    reference: dict,
    candidate: dict,
    sequences: list[str],
    replicates: int,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(replicates):
        selected = rng.integers(0, len(sequences), size=len(sequences))
        reference_sequence_means = []
        candidate_sequence_means = []
        for sequence_index in selected:
            sequence = sequences[sequence_index]
            reference_frames = reference["sequences"][sequence]["per_frame"]
            candidate_frames = candidate["sequences"][sequence]["per_frame"]
            if len(reference_frames) != 20 or len(candidate_frames) != 20:
                raise ValueError(f"{sequence} does not contain 20 frames")
            selected_blocks = rng.integers(0, 4, size=4)
            frame_indices = np.concatenate(
                [
                    np.arange(block * 5, block * 5 + 5)
                    for block in selected_blocks
                ]
            )
            reference_sequence_means.append(
                np.mean(
                    [
                        reference_frames[index]["epe_px"]
                        for index in frame_indices
                    ]
                )
            )
            candidate_sequence_means.append(
                np.mean(
                    [
                        candidate_frames[index]["epe_px"]
                        for index in frame_indices
                    ]
                )
            )
        reference_macro = float(np.mean(reference_sequence_means))
        candidate_macro = float(np.mean(candidate_sequence_means))
        gains.append(relative_gain(reference_macro, candidate_macro))
    gains = np.asarray(gains)
    return {
        "replicates": replicates,
        "unit": "paired sequence/five-frame block",
        "epe_gain_pct_mean": float(gains.mean()),
        "epe_gain_pct_ci95": [
            float(np.quantile(gains, 0.025)),
            float(np.quantile(gains, 0.975)),
        ],
        "positive_probability": float((gains > 0).mean()),
        "note": "Evaluation sampling uncertainty only; not seed uncertainty.",
    }


def main() -> None:
    args = parse_args()
    results = {
        "vda": load(args.vda),
        "ordered": load(args.ordered),
        "no_history": load(args.no_history),
        "singleton": load(args.singleton),
        "ordered_inference_no_history": load(
            args.ordered_inference_no_history
        ),
    }
    sequences = validate_compatible(results, args.cohort)
    macro = {
        name: {metric: result["macro"][metric] for metric in METRICS}
        for name, result in results.items()
    }
    vda_epe = macro["vda"]["epe_px"]
    ordered_epe = macro["ordered"]["epe_px"]
    gain = vda_epe - ordered_epe
    gain_pct = relative_gain(vda_epe, ordered_epe)
    improved_sequences = [
        sequence
        for sequence in sequences
        if (
            results["ordered"]["sequences"][sequence]["summary"]["epe_px"]
            < results["vda"]["sequences"][sequence]["summary"]["epe_px"]
        )
    ]
    removal_loss = (
        macro["ordered_inference_no_history"]["epe_px"] - ordered_epe
    )
    erased_fraction = removal_loss / gain if gain > 0 else float("-inf")

    accuracy_gate = {
        "macro_epe_gain_pct": gain_pct,
        "macro_epe_gain_at_least_5pct": gain_pct >= 5,
        "improved_sequences": improved_sequences,
        "required_improved_sequences": (
            2 if args.cohort == "development" else 6
        ),
        "sequence_direction_pass": len(improved_sequences)
        >= (2 if args.cohort == "development" else 6),
        "bad2_direction_pass": (
            macro["ordered"]["bad2_pct"] < macro["vda"]["bad2_pct"]
        ),
        "mae_direction_pass": (
            macro["ordered"]["mae_mm"] < macro["vda"]["mae_mm"]
        ),
    }
    if args.cohort == "development":
        if args.ordered_step150 is None or args.vda_step150 is None:
            raise ValueError("Development gate requires both step-150 results")
        ordered_step150 = load(args.ordered_step150)
        vda_step150 = load(args.vda_step150)
        validate_compatible(
            {
                "ordered_step150": ordered_step150,
                "vda_step150": vda_step150,
            },
            args.cohort,
        )
        accuracy_gate["step150_epe_gain_pct"] = relative_gain(
            vda_step150["macro"]["epe_px"],
            ordered_step150["macro"]["epe_px"],
        )
        accuracy_gate["step150_direction_pass"] = (
            ordered_step150["macro"]["epe_px"]
            < vda_step150["macro"]["epe_px"]
        )

    mechanism_gate = {
        "ordered_beats_trained_no_history": (
            ordered_epe < macro["no_history"]["epe_px"]
        ),
        "ordered_vs_trained_no_history_epe_gain_pct": relative_gain(
            macro["no_history"]["epe_px"], ordered_epe
        ),
        "ordered_inference_removal_loss_epe": removal_loss,
        "vda_relative_gain_erased_fraction": erased_fraction,
        "at_least_half_gain_erased": erased_fraction >= 0.5,
    }
    accuracy_pass = all(
        value
        for key, value in accuracy_gate.items()
        if key.endswith("_pass") or key.endswith("_at_least_5pct")
    )
    mechanism_pass = (
        mechanism_gate["ordered_beats_trained_no_history"]
        and mechanism_gate["at_least_half_gain_erased"]
    )
    output = {
        "cohort": args.cohort,
        "macro": macro,
        "accuracy_gate": accuracy_gate,
        "mechanism_gate": mechanism_gate,
        "accuracy_pass": accuracy_pass,
        "mechanism_pass": mechanism_pass,
        "interpretation": (
            "mechanism screen passes"
            if accuracy_pass and mechanism_pass
            else "engineering accuracy only"
            if accuracy_pass
            else "pilot fails"
        ),
        "bootstrap": paired_bootstrap(
            results["vda"],
            results["ordered"],
            sequences,
            args.bootstrap_replicates,
            args.seed,
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
