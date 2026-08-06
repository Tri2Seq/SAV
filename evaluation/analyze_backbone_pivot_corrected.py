"""Apply the frozen protocol-corrected eight-video and unseen-d7 gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_backbone_pilot import (
    METRICS,
    paired_bootstrap,
    relative_gain,
)


BRANCHES = ("vda", "no_history", "ordered", "singleton")
D6 = tuple(f"d6k{index}" for index in range(1, 5))
D7 = tuple(f"d7k{index}" for index in range(1, 5))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    for branch in BRANCHES:
        parser.add_argument(f"--{branch}_d6", type=Path, required=True)
        parser.add_argument(f"--{branch}_d7", type=Path, required=True)
    parser.add_argument("--bootstrap_replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_group(path: Path, cohort: str, expected: tuple[str, ...]) -> dict:
    result = json.loads(path.read_text())
    if set(result["sequences"]) != set(expected):
        raise ValueError(f"{path} has wrong sequences")
    protocol = result["protocol"]
    if (
        protocol["cohort"] != cohort
        or protocol["max_frames"] != 20
        or protocol["window_size"] != 5
        or protocol["input_height"] != 256
    ):
        raise ValueError(f"{path} has wrong protocol: {protocol}")
    return result


def merge(d6: dict, d7: dict) -> dict:
    return {"sequences": {**d6["sequences"], **d7["sequences"]}}


def macro(result: dict, sequences: tuple[str, ...]) -> dict[str, float]:
    return {
        metric: sum(
            result["sequences"][sequence]["summary"][metric]
            for sequence in sequences
        )
        / len(sequences)
        for metric in METRICS
    }


def comparison(
    results: dict[str, dict],
    sequences: tuple[str, ...],
    replicates: int,
    seed: int,
    required_directions: int,
) -> tuple[dict, dict]:
    macros = {
        branch: macro(result, sequences)
        for branch, result in results.items()
    }
    improved = [
        sequence
        for sequence in sequences
        if (
            results["no_history"]["sequences"][sequence]["summary"]["epe_px"]
            < results["vda"]["sequences"][sequence]["summary"]["epe_px"]
        )
    ]
    bootstrap = paired_bootstrap(
        results["vda"],
        results["no_history"],
        list(sequences),
        replicates,
        seed,
    )
    gain_pct = relative_gain(
        macros["vda"]["epe_px"],
        macros["no_history"]["epe_px"],
    )
    gate = {
        "macro_epe_gain_pct": gain_pct,
        "macro_epe_gain_at_least_5pct": gain_pct >= 5,
        "improved_sequences": improved,
        "required_improved_sequences": required_directions,
        "sequence_direction_pass": len(improved) >= required_directions,
        "bad2_direction_pass": (
            macros["no_history"]["bad2_pct"] < macros["vda"]["bad2_pct"]
        ),
        "mae_direction_pass": (
            macros["no_history"]["mae_mm"] < macros["vda"]["mae_mm"]
        ),
        "beats_ordered": (
            macros["no_history"]["epe_px"] < macros["ordered"]["epe_px"]
        ),
        "beats_singleton": (
            macros["no_history"]["epe_px"] < macros["singleton"]["epe_px"]
        ),
        "bootstrap_ci_excludes_zero": (
            bootstrap["epe_gain_pct_ci95"][0] > 0
        ),
    }
    pass_keys = [
        "macro_epe_gain_at_least_5pct",
        "sequence_direction_pass",
        "bad2_direction_pass",
        "mae_direction_pass",
        "beats_ordered",
        "beats_singleton",
        "bootstrap_ci_excludes_zero",
    ]
    return {
        "macro": macros,
        "gate": gate,
        "pass": all(gate[key] for key in pass_keys),
    }, bootstrap


def main() -> None:
    args = parse_args()
    d6_results = {}
    d7_results = {}
    combined_results = {}
    for branch in BRANCHES:
        d6 = load_group(
            getattr(args, f"{branch}_d6"),
            "confirmation_d6",
            D6,
        )
        d7 = load_group(
            getattr(args, f"{branch}_d7"),
            "confirmation_d7",
            D7,
        )
        d6_results[branch] = d6
        d7_results[branch] = d7
        combined_results[branch] = merge(d6, d7)

    combined, combined_bootstrap = comparison(
        combined_results,
        D6 + D7,
        args.bootstrap_replicates,
        args.seed,
        required_directions=5,
    )
    d6, _ = comparison(
        d6_results,
        D6,
        args.bootstrap_replicates,
        args.seed,
        required_directions=3,
    )
    d7, d7_bootstrap = comparison(
        d7_results,
        D7,
        args.bootstrap_replicates,
        args.seed,
        required_directions=3,
    )
    output = {
        "status": "protocol-corrected, branch-locked, partially revealed validation",
        "combined": combined,
        "d6_revealed": d6,
        "d7_previously_unseen_by_this_run": d7,
        "combined_bootstrap": combined_bootstrap,
        "d7_bootstrap": d7_bootstrap,
        "confirmation_pass": combined["pass"] and d7["pass"],
        "claim_boundary": (
            "Post-selected and protocol-corrected SCARED validation only; "
            "evaluation-sampling uncertainty is not seed uncertainty."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
