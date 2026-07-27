"""Summarize model and organ generality of motion-aligned filtering."""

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


def metrics(record: dict, alignment: str) -> np.ndarray:
    values = (
        record["headline"]["depth"]
        if alignment == "headline"
        else record[alignment]["metrics"]
    )
    return np.asarray([values[key] for key in METRICS], dtype=np.float64)


def load(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def paired(
    method: np.ndarray,
    reference: np.ndarray,
    draws: int,
    rng: np.random.Generator,
) -> dict:
    delta = method - reference
    indices = rng.integers(
        0, len(delta), size=(draws, len(delta))
    )
    samples = delta[indices].mean(axis=1)
    return {
        "reference_mean": dict(zip(METRICS, reference.mean(axis=0).tolist())),
        "method_mean": dict(zip(METRICS, method.mean(axis=0).tolist())),
        "paired_delta": dict(zip(METRICS, delta.mean(axis=0).tolist())),
        "improved_units": dict(
            zip(METRICS, (delta < 0).sum(axis=0).tolist())
        ),
        "num_units": len(delta),
        "bootstrap_95_ci": dict(
            zip(
                METRICS,
                np.percentile(samples, (2.5, 97.5), axis=0)
                .T.tolist(),
            )
        ),
    }


def scared_base(root: Path) -> tuple[np.ndarray, np.ndarray]:
    reference = []
    method = []
    for dataset in (8, 9):
        for keyframe in range(4):
            clip = f"d{dataset}_k{keyframe}"
            reference.append(
                metrics(
                    load(root / f"sav_exact_scared_{clip}.json"),
                    "headline",
                )
            )
            method.append(
                metrics(
                    load(root / f"motion_filter_base_test_{clip}.json"),
                    "headline",
                )
            )
    return np.stack(method), np.stack(reference)


def defom_drends(root: Path) -> tuple[np.ndarray, np.ndarray]:
    reference = []
    method = []
    for sequence in range(3):
        suffix = f"seq{sequence:02d}.json"
        reference.append(
            metrics(
                load(root / f"defom_middlebury_drends_{suffix}"),
                "sequence_depth_alignment",
            )
        )
        method.append(
            metrics(
                load(root / f"motion_filter_defom_drends_{suffix}"),
                "fixed_sequence_depth_alignment",
            )
        )
    return np.stack(method), np.stack(reference)


def untouched_drends(
    root: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    base = []
    base_motion = []
    direct = []
    motion = []
    for sequence in range(3, 15):
        suffix = f"seq{sequence:02d}.json"
        base.append(
            metrics(
                load(root / f"drends_untouched_base_{suffix}"),
                "sequence_depth_alignment",
            )
        )
        base_motion.append(
            metrics(
                load(root / f"drends_untouched_base_motion_{suffix}"),
                "fixed_sequence_depth_alignment",
            )
        )
        direct.append(
            metrics(
                load(root / f"drends_untouched_direct_seed0_{suffix}"),
                "fixed_sequence_depth_alignment",
            )
        )
        motion.append(
            metrics(
                load(root / f"drends_untouched_motion_seed0_{suffix}"),
                "fixed_sequence_depth_alignment",
            )
        )
    return (
        np.stack(motion),
        np.stack(direct),
        np.stack(base_motion),
        np.stack(base),
    )


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    scared_method, scared_reference = scared_base(args.results_dir)
    defom_method, defom_reference = defom_drends(args.results_dir)
    (
        untouched_method,
        untouched_direct,
        untouched_base_motion,
        untouched_base,
    ) = untouched_drends(args.results_dir)
    output = {
        "protocol": {
            "scared": "dataset 8/9 k0--3; static k4 excluded",
            "defom": "DRENDS Seq00--02",
            "untouched": (
                "DRENDS Seq03--14; four organs and three illumination levels"
            ),
            "draws": args.draws,
        },
        "released_sav_scared": paired(
            scared_method, scared_reference, args.draws, rng
        ),
        "defom_drends": paired(
            defom_method, defom_reference, args.draws, rng
        ),
        "untouched_drends_vs_direct": paired(
            untouched_method, untouched_direct, args.draws, rng
        ),
        "untouched_base_motion_vs_base": paired(
            untouched_base_motion, untouched_base, args.draws, rng
        ),
        "untouched_direct_vs_base": paired(
            untouched_direct, untouched_base, args.draws, rng
        ),
    }
    rendered = json.dumps(output, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
