"""Verify that the corrected d6 audit reproduces the partially revealed run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DISCLOSED_EPE = {
    "vda": {
        "d6k1": 0.9086914271116256,
        "d6k2": 1.0413222283124923,
        "d6k3": 1.2327169924974442,
        "d6k4": 1.253591376543045,
    },
    "ordered": {
        "d6k1": 0.8490875482559204,
        "d6k2": 0.982882958650589,
        "d6k3": 1.227853137254715,
        "d6k4": 1.2236116886138917,
    },
    "no_history": {
        "d6k1": 0.8040039479732514,
        "d6k2": 0.9432026982307434,
        "d6k3": 1.1896456271409988,
        "d6k4": 1.1978136330842972,
    },
    "singleton": {
        "d6k1": 0.9353487730026245,
        "d6k2": 1.0371994823217392,
        "d6k3": 1.254514291882515,
        "d6k4": 1.2857817232608795,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    for branch in DISCLOSED_EPE:
        parser.add_argument(f"--{branch}", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checks = {}
    for branch, expected in DISCLOSED_EPE.items():
        result = json.loads(getattr(args, branch).read_text())
        actual_names = set(result["sequences"])
        if actual_names != set(expected):
            raise ValueError(f"{branch} d6 sequences mismatch: {actual_names}")
        protocol = result["protocol"]
        if (
            protocol["cohort"] != "confirmation_d6"
            or protocol["max_frames"] != 20
            or protocol["window_size"] != 5
            or protocol["input_height"] != 256
        ):
            raise ValueError(f"{branch} protocol mismatch: {protocol}")
        branch_checks = {}
        for sequence, expected_epe in expected.items():
            actual_epe = result["sequences"][sequence]["summary"]["epe_px"]
            branch_checks[sequence] = {
                "disclosed_epe_px": expected_epe,
                "reproduced_epe_px": actual_epe,
                "rounded_5dp_equal": (
                    round(actual_epe, 5) == round(expected_epe, 5)
                ),
            }
        checks[branch] = branch_checks
    passed = all(
        item["rounded_5dp_equal"]
        for branch in checks.values()
        for item in branch.values()
    )
    output = {
        "status": "post-opening d6 reproducibility audit",
        "precision": "rounded to five decimal places",
        "checks": checks,
        "reproduction_pass": passed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))
    if not passed:
        raise SystemExit("d6 reproduction failed; d7 must remain unopened")


if __name__ == "__main__":
    main()
