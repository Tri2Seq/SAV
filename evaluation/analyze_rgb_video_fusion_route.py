"""Evaluate a prediction-only clip fallback for a trained spatial fusion gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = ("epe_px", "bad1_pct", "bad2_pct")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate_result", type=Path, required=True)
    parser.add_argument("--promoted_root", type=Path, required=True)
    parser.add_argument("--p95_threshold", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def mean_metrics(rows: list[dict]) -> dict:
    return {key: float(np.mean([row[key] for row in rows])) for key in METRICS}


def improvement(reference: dict, method: dict) -> dict:
    return {
        key: float((reference[key] - method[key]) / reference[key] * 100.0)
        for key in METRICS
    }


def main() -> None:
    args = parse_args()
    gate = json.loads(args.gate_result.read_text())
    per_clip = {}
    for clip, rows in gate["per_clip"].items():
        prediction_dir = args.promoted_root / clip
        predictions = [
            np.load(path, mmap_mode="r") for path in sorted(prediction_dir.glob("*.npy"))
        ]
        p95 = float(np.percentile(np.stack(predictions), 95.0))
        fallback = p95 > args.p95_threshold
        per_clip[clip] = {
            "prediction_p95_px": p95,
            "branch": "promoted" if fallback else "fusion",
            "promoted": rows["promoted"],
            "expert": rows["expert"],
            "route": rows["promoted"] if fallback else rows["fusion"],
        }

    overall = {
        name: mean_metrics([rows[name] for rows in per_clip.values()])
        for name in ("promoted", "expert", "route")
    }
    output = {
        "protocol": {
            "inputs": "stereo RGB video only",
            "routing_observable": "95th percentile of promoted disparity prediction",
            "p95_threshold_px": args.p95_threshold,
            "threshold_selected_on": "SCARED datasets6-7 validation",
            "training_data": "SCARED datasets1-5 only",
            "datasets8_9_accessed": False,
        },
        "overall": overall,
        "relative_improvement_percent": {
            name: improvement(overall[name], overall["route"])
            for name in ("promoted", "expert")
        },
        "per_clip": per_clip,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
