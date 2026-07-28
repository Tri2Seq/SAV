"""Compare clean/counterfactual invariance across radiance-training controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


CLIPS = ("d3_k3", "d4_k3", "d5_k1")
METHODS = ("paired_clean", "augmentation", "correct", "shuffled")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/material_radiance_invariance_analysis.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    per_method = {}
    for method in METHODS:
        rows = {}
        for clip in CLIPS:
            path = (
                args.results_dir
                / f"material_radiance_invariance_{method}_{clip}.json"
            )
            record = json.loads(path.read_text())
            rows[clip] = {
                "all_valid_mean_abs_px": record[
                    "all_valid_mean_abs_px"
                ],
                "center_valid_mean_abs_px": record[
                    "center_valid_mean_abs_px"
                ],
            }
        per_method[method] = rows

    macro = {
        method: {
            metric: float(
                np.mean([row[metric] for row in per_method[method].values()])
            )
            for metric in (
                "all_valid_mean_abs_px",
                "center_valid_mean_abs_px",
            )
        }
        for method in METHODS
    }
    gates = {
        "correct_all_valid_below_augmentation": (
            macro["correct"]["all_valid_mean_abs_px"]
            < macro["augmentation"]["all_valid_mean_abs_px"]
        ),
        "correct_all_valid_below_shuffled": (
            macro["correct"]["all_valid_mean_abs_px"]
            < macro["shuffled"]["all_valid_mean_abs_px"]
        ),
        "correct_center_below_augmentation": (
            macro["correct"]["center_valid_mean_abs_px"]
            < macro["augmentation"]["center_valid_mean_abs_px"]
        ),
        "correct_center_below_shuffled": (
            macro["correct"]["center_valid_mean_abs_px"]
            < macro["shuffled"]["center_valid_mean_abs_px"]
        ),
    }
    output = {
        "protocol": {
            "counterfactual": "identical correct material transport",
            "aggregation": "macro mean over held clips",
            "clips": list(CLIPS),
        },
        "per_method": per_method,
        "macro_mean_abs_px": macro,
        "gates": gates,
        "invariance_gate_pass": all(gates.values()),
    }
    rendered = json.dumps(output, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
