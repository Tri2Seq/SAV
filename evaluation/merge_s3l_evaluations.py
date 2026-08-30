#!/usr/bin/env python3
"""Merge disjoint clip shards emitted by evaluate_s3l_reproduction.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.evaluate_s3l_reproduction import DepthMetricAccumulator


METRIC_NAMES = (
    "abs_rel", "sq_rel", "rmse", "rmse_log", "delta1", "delta2", "delta3",
    "depth_mae_mm", "epe_px", "bad2",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    payloads = [json.loads(path.read_text()) for path in args.inputs]
    reference = payloads[0]["protocol"]
    invariant_fields = ("checkpoint_epoch", "model_stage", "output_branch")
    for payload in payloads[1:]:
        for field in invariant_fields:
            if payload["protocol"][field] != reference[field]:
                raise ValueError(f"Evaluation shards disagree on {field}")

    per_clip: dict[str, dict] = {}
    accumulators: dict[str, DepthMetricAccumulator] = {}
    for payload in payloads:
        for clip, row in payload["per_clip"].items():
            if clip in per_clip:
                raise ValueError(f"Clip appears in more than one shard: {clip}")
            per_clip[clip] = row
            stats = payload.get("sufficient_statistics", {}).get(clip)
            if stats is None:
                raise ValueError(f"Shard lacks sufficient statistics for {clip}")
            accumulators[clip] = DepthMetricAccumulator(**stats)

    macro = {
        name: float(np.mean([row[name] for row in per_clip.values()]))
        for name in METRIC_NAMES
    }
    pooled_accumulator = DepthMetricAccumulator()
    for accumulator in accumulators.values():
        pooled_accumulator.merge(accumulator)
    pooled = pooled_accumulator.finalize()
    result = {
        "protocol": {
            "frames": sum(row["frames"] for row in per_clip.values()),
            "clips": len(per_clip),
            "deduplicated_by_frame_id": True,
            "checkpoint_epoch": reference["checkpoint_epoch"],
            "model_stage": reference["model_stage"],
            "output_branch": reference["output_branch"],
            "selected_clips": sorted(per_clip),
            "merged_from_shards": [str(path) for path in args.inputs],
        },
        "macro_equal_clip": macro,
        "pooled_valid_pixel": pooled,
        "per_clip": dict(sorted(per_clip.items())),
        "sufficient_statistics": {
            clip: vars(accumulator) for clip, accumulator in sorted(accumulators.items())
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"macro_equal_clip": macro, "pooled_valid_pixel": pooled}, indent=2))


if __name__ == "__main__":
    main()
