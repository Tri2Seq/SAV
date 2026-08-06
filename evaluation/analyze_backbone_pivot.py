"""Apply the frozen post-selection confirmation gate for no-history StreamVGGT."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_backbone_pilot import (
    METRICS,
    load,
    paired_bootstrap,
    relative_gain,
    validate_compatible,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vda", type=Path, required=True)
    parser.add_argument("--no_history", type=Path, required=True)
    parser.add_argument("--ordered", type=Path, required=True)
    parser.add_argument("--singleton", type=Path, required=True)
    parser.add_argument("--bootstrap_replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def macro(results: dict) -> dict[str, float]:
    return {metric: results["macro"][metric] for metric in METRICS}


def group_epe(results: dict, prefix: str) -> float:
    values = [
        sequence["summary"]["epe_px"]
        for name, sequence in results["sequences"].items()
        if name.startswith(prefix)
    ]
    if len(values) != 5:
        raise ValueError(f"Expected five {prefix} sequences, got {len(values)}")
    return sum(values) / len(values)


def main() -> None:
    args = parse_args()
    results = {
        "vda": load(args.vda),
        "no_history": load(args.no_history),
        "ordered": load(args.ordered),
        "singleton": load(args.singleton),
    }
    sequences = validate_compatible(results, "confirmation")
    macros = {name: macro(result) for name, result in results.items()}
    bootstrap = paired_bootstrap(
        results["vda"],
        results["no_history"],
        sequences,
        args.bootstrap_replicates,
        args.seed,
    )
    improved_sequences = [
        sequence
        for sequence in sequences
        if (
            results["no_history"]["sequences"][sequence]["summary"]["epe_px"]
            < results["vda"]["sequences"][sequence]["summary"]["epe_px"]
        )
    ]
    group_gains = {
        prefix: relative_gain(
            group_epe(results["vda"], prefix),
            group_epe(results["no_history"], prefix),
        )
        for prefix in ("d6", "d7")
    }
    gate = {
        "macro_epe_gain_pct": relative_gain(
            macros["vda"]["epe_px"],
            macros["no_history"]["epe_px"],
        ),
        "macro_epe_gain_at_least_5pct": (
            relative_gain(
                macros["vda"]["epe_px"],
                macros["no_history"]["epe_px"],
            )
            >= 5
        ),
        "improved_sequences": improved_sequences,
        "improved_sequences_at_least_6": len(improved_sequences) >= 6,
        "d6_macro_epe_gain_pct": group_gains["d6"],
        "d6_direction_pass": group_gains["d6"] > 0,
        "d7_macro_epe_gain_pct": group_gains["d7"],
        "d7_direction_pass": group_gains["d7"] > 0,
        "bad2_direction_pass": (
            macros["no_history"]["bad2_pct"] < macros["vda"]["bad2_pct"]
        ),
        "mae_direction_pass": (
            macros["no_history"]["mae_mm"] < macros["vda"]["mae_mm"]
        ),
        "bootstrap_ci_excludes_zero": (
            bootstrap["epe_gain_pct_ci95"][0] > 0
        ),
        "beats_ordered": (
            macros["no_history"]["epe_px"] < macros["ordered"]["epe_px"]
        ),
        "beats_singleton": (
            macros["no_history"]["epe_px"] < macros["singleton"]["epe_px"]
        ),
    }
    pass_keys = [
        "macro_epe_gain_at_least_5pct",
        "improved_sequences_at_least_6",
        "d6_direction_pass",
        "d7_direction_pass",
        "bad2_direction_pass",
        "mae_direction_pass",
        "bootstrap_ci_excludes_zero",
        "beats_ordered",
        "beats_singleton",
    ]
    output = {
        "cohort": "confirmation",
        "selected_candidate": "StreamVGGT position-matched no-history",
        "selection_status": "post-selection exploratory pivot",
        "macro": macros,
        "gate": gate,
        "confirmation_pass": all(gate[key] for key in pass_keys),
        "bootstrap": bootstrap,
        "claim_boundary": (
            "Evaluation-sampling confirmation only; no seed robustness, "
            "temporal-cache mechanism, or intrinsic-feature-superiority claim."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
