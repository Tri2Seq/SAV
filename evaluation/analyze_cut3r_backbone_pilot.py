"""Apply the preregistered full-canvas and valid-ROI CUT3R gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = ("epe_px", "bad2_pct", "mae_mm", "absrel", "dtce_mm")
SEQUENCES = ("d3k3", "d4k3", "d5k1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    for name in (
        "vda",
        "vda_wide",
        "stateful",
        "reset_history",
        "vda_step150",
        "stateful_step150",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--stateful_switched_reset", type=Path)
    parser.add_argument("--bootstrap_replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load(path: Path) -> dict:
    result = json.loads(path.read_text())
    if tuple(sorted(result["sequences"])) != SEQUENCES:
        raise ValueError(f"{path} has wrong sequences")
    protocol = result["protocol"]
    if (
        protocol["cohort"] != "development"
        or protocol["window_size"] != 5
        or protocol["max_frames"] != 20
        or protocol["input_height"] != 256
        or protocol["iters"] != 20
    ):
        raise ValueError(f"{path} has wrong protocol: {protocol}")
    return result


def gain(reference: float, candidate: float) -> float:
    return 100 * (reference - candidate) / reference


def domain_summary(result: dict, domain: str) -> dict[str, float]:
    key = "macro" if domain == "full" else "valid_roi_macro"
    return {metric: result[key][metric] for metric in METRICS}


def frame_rows(result: dict, sequence: str, domain: str) -> list[dict]:
    key = "per_frame" if domain == "full" else "valid_roi_per_frame"
    return result["sequences"][sequence][key]


def paired_bootstrap(
    reference: dict,
    candidate: dict,
    domain: str,
    replicates: int,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(replicates):
        selected_sequences = rng.integers(0, len(SEQUENCES), len(SEQUENCES))
        reference_means = []
        candidate_means = []
        for sequence_index in selected_sequences:
            sequence = SEQUENCES[sequence_index]
            reference_frames = frame_rows(reference, sequence, domain)
            candidate_frames = frame_rows(candidate, sequence, domain)
            selected_blocks = rng.integers(0, 4, 4)
            indices = np.concatenate(
                [
                    np.arange(block * 5, block * 5 + 5)
                    for block in selected_blocks
                ]
            )
            reference_means.append(
                np.mean([reference_frames[index]["epe_px"] for index in indices])
            )
            candidate_means.append(
                np.mean([candidate_frames[index]["epe_px"] for index in indices])
            )
        gains.append(
            gain(float(np.mean(reference_means)), float(np.mean(candidate_means)))
        )
    values = np.asarray(gains)
    return {
        "replicates": replicates,
        "unit": "paired sequence/five-frame block",
        "gain_pct_mean": float(values.mean()),
        "gain_pct_ci95": [
            float(np.quantile(values, 0.025)),
            float(np.quantile(values, 0.975)),
        ],
        "positive_probability": float((values > 0).mean()),
    }


def improved_sequences(
    reference: dict,
    candidate: dict,
    domain: str,
) -> list[str]:
    key = "summary" if domain == "full" else "valid_roi_summary"
    return [
        sequence
        for sequence in SEQUENCES
        if (
            candidate["sequences"][sequence][key]["epe_px"]
            < reference["sequences"][sequence][key]["epe_px"]
        )
    ]


def evaluate_domain(
    results: dict[str, dict],
    domain: str,
    replicates: int,
    seed: int,
) -> dict:
    macro = {
        name: domain_summary(result, domain)
        for name, result in results.items()
    }
    bootstrap = paired_bootstrap(
        results["vda"],
        results["stateful"],
        domain,
        replicates,
        seed,
    )
    stateful_directions = improved_sequences(
        results["vda"],
        results["stateful"],
        domain,
    )
    wide_directions = improved_sequences(
        results["vda_wide"],
        results["stateful"],
        domain,
    )
    reset_directions = improved_sequences(
        results["reset_history"],
        results["stateful"],
        domain,
    )
    primary = {
        "vda_epe_gain_pct": gain(
            macro["vda"]["epe_px"], macro["stateful"]["epe_px"]
        ),
        "vda_epe_gain_at_least_7pct": gain(
            macro["vda"]["epe_px"], macro["stateful"]["epe_px"]
        )
        >= 7,
        "vda_improved_sequences": stateful_directions,
        "vda_direction_pass": len(stateful_directions) >= 2,
        "bad2_direction_pass": (
            macro["stateful"]["bad2_pct"] < macro["vda"]["bad2_pct"]
        ),
        "mae_direction_pass": (
            macro["stateful"]["mae_mm"] < macro["vda"]["mae_mm"]
        ),
        "step150_direction_pass": (
            macro["stateful_step150"]["epe_px"]
            < macro["vda_step150"]["epe_px"]
        ),
        "bootstrap_ci_excludes_zero": bootstrap["gain_pct_ci95"][0] > 0,
        "wide_epe_gain_pct": gain(
            macro["vda_wide"]["epe_px"], macro["stateful"]["epe_px"]
        ),
        "wide_epe_gain_at_least_5pct": gain(
            macro["vda_wide"]["epe_px"], macro["stateful"]["epe_px"]
        )
        >= 5,
        "wide_improved_sequences": wide_directions,
        "wide_direction_pass": len(wide_directions) >= 2,
    }
    primary_pass = all(
        value
        for key, value in primary.items()
        if key.endswith("_pass")
        or key.endswith("_at_least_7pct")
        or key.endswith("_at_least_5pct")
        or key == "bootstrap_ci_excludes_zero"
    )

    if "stateful_switched_reset" not in results:
        return {
            "macro": macro,
            "primary": primary,
            "primary_pass": primary_pass,
            "mechanism": "not evaluated before the primary gate passes",
            "mechanism_pass": None,
            "bootstrap": bootstrap,
        }

    state_gain = (
        macro["vda"]["epe_px"] - macro["stateful"]["epe_px"]
    ) / macro["vda"]["epe_px"]
    switched_gain = (
        macro["vda"]["epe_px"] - macro["stateful_switched_reset"]["epe_px"]
    ) / macro["vda"]["epe_px"]
    erasure = (
        1 - switched_gain / state_gain
        if state_gain > 0
        else float("-inf")
    )
    mechanism = {
        "stateful_vs_reset_gain_pct": gain(
            macro["reset_history"]["epe_px"],
            macro["stateful"]["epe_px"],
        ),
        "stateful_vs_reset_at_least_5pct": gain(
            macro["reset_history"]["epe_px"],
            macro["stateful"]["epe_px"],
        )
        >= 5,
        "reset_improved_sequences": reset_directions,
        "reset_direction_pass": len(reset_directions) >= 2,
        "vda_relative_gain_erased_fraction": erasure,
        "at_least_half_gain_erased": erasure >= 0.5,
    }
    mechanism_pass = all(
        value
        for key, value in mechanism.items()
        if key.endswith("_pass")
        or key.endswith("_at_least_5pct")
        or key == "at_least_half_gain_erased"
    )
    return {
        "macro": macro,
        "primary": primary,
        "primary_pass": primary_pass,
        "mechanism": mechanism,
        "mechanism_pass": mechanism_pass,
        "bootstrap": bootstrap,
    }


def main() -> None:
    args = parse_args()
    results = {
        name: load(getattr(args, name))
        for name in (
            "vda",
            "vda_wide",
            "stateful",
            "reset_history",
            "vda_step150",
            "stateful_step150",
        )
    }
    if args.stateful_switched_reset is not None:
        results["stateful_switched_reset"] = load(
            args.stateful_switched_reset
        )
    full = evaluate_domain(
        results,
        "full",
        args.bootstrap_replicates,
        args.seed,
    )
    valid_roi = evaluate_domain(
        results,
        "valid_roi",
        args.bootstrap_replicates,
        args.seed,
    )
    vda_epe = results["vda"]["macro"]["epe_px"]
    sentinel_relative_error = abs(vda_epe - 3.426924) / 3.426924
    sentinel_pass = sentinel_relative_error <= 0.005
    output = {
        "status": "single-seed development engineering screen",
        "vda_sentinel": {
            "observed_epe": vda_epe,
            "archived_epe": 3.426924,
            "relative_error_pct": 100 * sentinel_relative_error,
            "pass": sentinel_pass,
        },
        "full": full,
        "valid_roi": valid_roi,
        "primary_pass": (
            sentinel_pass
            and full["primary_pass"]
            and valid_roi["primary_pass"]
        ),
        "mechanism_pass": (
            sentinel_pass
            and full["primary_pass"]
            and valid_roi["primary_pass"]
            and full["mechanism_pass"] is True
            and valid_roi["mechanism_pass"] is True
        ),
        "claim_boundary": (
            "Single-seed, three-clip development screen. A pass authorizes "
            "further validation; it is not a doctoral contribution."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
