"""Evaluate the fixed SCARED-selected equal ensemble on FlexEndoStereo."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from evaluate_flexendo_locked_route import (
    SEQUENCES,
    evaluate_checkpoint,
    frame_metrics,
    macro,
    paired_ids,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, default=Path("/tmp/flexendo_locked_gt"))
    parser.add_argument("--image_cache", type=Path, default=Path("/tmp/flexendo_data/test"))
    parser.add_argument("--promoted_cache", type=Path, required=True)
    parser.add_argument("--adapted_checkpoint", type=Path, required=True)
    parser.add_argument("--adapted_cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    return parser.parse_args()


def aggregate_rows(rows: list[dict]) -> dict[str, float | int]:
    total = sum(row["valid_pixels"] for row in rows)
    return {
        metric: float(
            sum(row[metric] * row["valid_pixels"] for row in rows) / total
        )
        for metric in ("epe_px", "bad1_pct", "bad2_pct")
    } | {"frames": len(rows), "valid_pixels": total}


def evaluate_cached(
    data_root: Path,
    promoted_cache: Path,
    adapted_cache: Path,
) -> tuple[dict, dict]:
    promoted_results = {}
    equal_results = {}
    for sequence in SEQUENCES:
        ids = paired_ids(data_root / sequence)
        promoted = np.load(promoted_cache / f"{sequence}.npy").astype(np.float32)
        adapted = np.load(adapted_cache / f"{sequence}.npy").astype(np.float32)
        if len(promoted) != len(ids) or len(adapted) != len(ids):
            raise RuntimeError(f"{sequence}: prediction count does not match GT")
        rows = {"promoted": [], "equal": []}
        for frame_id, promoted_frame, adapted_frame in zip(ids, promoted, adapted):
            target = np.load(
                data_root / sequence / "disparity" / f"{frame_id}.npy"
            ).astype(np.float32)
            mask = cv2.imread(
                str(data_root / sequence / "mask" / f"{frame_id}.png"),
                cv2.IMREAD_UNCHANGED,
            )
            rows["promoted"].append(frame_metrics(promoted_frame, target, mask))
            rows["equal"].append(
                frame_metrics(0.5 * promoted_frame + 0.5 * adapted_frame, target, mask)
            )
        promoted_results[sequence] = aggregate_rows(rows["promoted"])
        equal_results[sequence] = aggregate_rows(rows["equal"])
    return promoted_results, equal_results


def main() -> None:
    args = parse_args()
    torch.cuda.set_device(args.gpu)
    torch.set_num_threads(4)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    adapted = evaluate_checkpoint(
        args.data_root,
        args.image_cache,
        args.adapted_checkpoint,
        height=512,
        iters=20,
        prediction_cache=args.adapted_cache,
    )
    promoted, equal = evaluate_cached(
        args.data_root,
        args.promoted_cache,
        args.adapted_cache,
    )
    macro_metrics = {
        "promoted": macro(promoted),
        "adapted": macro(adapted),
        "fixed_equal_ensemble": macro(equal),
    }
    wins = {
        metric: (
            macro_metrics["fixed_equal_ensemble"][metric]
            < macro_metrics["promoted"][metric]
        )
        for metric in ("epe_px", "bad1_pct", "bad2_pct")
    }
    wins["all_three"] = all(wins.values())
    output = {
        "protocol": {
            "status": "external_private_sparse_static_stereo_evaluation",
            "dataset": "FlexEndoStereo_v1",
            "dataset_ownership": "laboratory-private",
            "sequences": list(SEQUENCES),
            "total_pairs": sum(len(paired_ids(args.data_root / name)) for name in SEQUENCES),
            "temporal_components": "not evaluated; FlexEndoStereo is sparse static stereo",
            "adapted_checkpoint": str(args.adapted_checkpoint),
            "adapted_inference": {"input_height": 512, "iterations": 20},
            "fixed_ensemble": "0.5 * promoted + 0.5 * adapted disparity",
            "selection": "weight frozen on SCARED LOCO; no FlexEndoStereo tuning",
            "gt_provenance": (
                "Real depth-camera point clouds transformed into the left endoscope "
                "frame, Poisson-densified, and rendered to disparity."
            ),
        },
        "macro": macro_metrics,
        "relative_improvement_vs_promoted_pct": {
            metric: float(
                100.0
                * (
                    macro_metrics["promoted"][metric]
                    - macro_metrics["fixed_equal_ensemble"][metric]
                )
                / macro_metrics["promoted"][metric]
            )
            for metric in ("epe_px", "bad1_pct", "bad2_pct")
        },
        "fixed_equal_ensemble_wins_vs_promoted": wins,
        "per_sequence": {
            sequence: {
                "promoted": promoted[sequence],
                "adapted": adapted[sequence],
                "fixed_equal_ensemble": equal[sequence],
            }
            for sequence in SEQUENCES
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output["macro"], indent=2))
    print(json.dumps(output["fixed_equal_ensemble_wins_vs_promoted"], indent=2))


if __name__ == "__main__":
    main()
