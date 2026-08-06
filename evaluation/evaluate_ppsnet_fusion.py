"""Evaluate PPSNet-to-SAV residual fusion without materializing predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from fuse_ppsnet_prior import align_prior


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--sav_root", type=Path, required=True)
    parser.add_argument("--pps", action="append", required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--alphas", nargs="+", type=float, default=(0.05, 0.1, 0.25, 0.5))
    parser.add_argument("--max_deltas", nargs="+", type=float, default=(0.25, 0.5, 1.0, 2.0))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    priors = {}
    for item in args.pps:
        name, path = item.split("=", 1)
        priors[name] = Path(path)
    settings = [
        (name, alpha, max_delta)
        for name in priors
        for alpha in args.alphas
        for max_delta in args.max_deltas
    ]
    rows = {"sav": {clip: [] for clip in args.clips}}
    for name, alpha, max_delta in settings:
        rows[f"{name}_a{alpha}_d{max_delta}"] = {
            clip: [] for clip in args.clips
        }

    for clip in args.clips:
        dataset, keyframe = clip.split("k")
        keyframe_root = (
            args.data_root
            / f"dataset_{int(dataset[1:])}"
            / f"keyframe_{int(keyframe)}"
        )
        calibration = json.loads((keyframe_root / "stereo_calib.json").read_text())
        depth_to_disparity = -float(calibration["P2"]["data"][3])
        targets = sorted((keyframe_root / "data/disparity").glob("*.png"))
        for index, target_path in enumerate(targets[: args.max_frames]):
            target = cv2.imread(str(target_path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 128.0
            anchor = np.load(
                args.sav_root / clip / f"disparity_{index:05d}.npy"
            ).astype(np.float32).squeeze()
            valid = (target > 0) & np.isfinite(anchor) & (anchor > 0)

            def metrics(prediction: np.ndarray) -> tuple[float, float, float]:
                error = np.abs(prediction[valid] - target[valid])
                depth_error = np.abs(
                    depth_to_disparity / prediction[valid]
                    - depth_to_disparity / target[valid]
                )
                return float(error.mean()), float((error > 2).mean() * 100), float(depth_error.mean())

            rows["sav"][clip].append(metrics(anchor))
            aligned = {
                name: align_prior(
                    np.load(root / clip / f"disparity_{index:05d}.npy").astype(np.float32).squeeze(),
                    anchor,
                )
                for name, root in priors.items()
            }
            for name, alpha, max_delta in settings:
                fused = anchor + alpha * np.clip(
                    aligned[name] - anchor, -max_delta, max_delta
                )
                rows[f"{name}_a{alpha}_d{max_delta}"][clip].append(metrics(fused))

    result = {}
    for method, clips in rows.items():
        per_clip = {
            clip: {
                key: float(np.mean(np.asarray(values), axis=0)[column])
                for column, key in enumerate(("epe", "bad2", "mae_mm"))
            }
            for clip, values in clips.items()
        }
        result[method] = {
            "macro": {
                key: float(np.mean([row[key] for row in per_clip.values()]))
                for key in ("epe", "bad2", "mae_mm")
            },
            "per_clip": per_clip,
        }
    base = result["sav"]["macro"]
    ranking = sorted(
        (
            {
                "method": method,
                **values["macro"],
                "epe_gain_pct": 100.0 * (base["epe"] - values["macro"]["epe"]) / base["epe"],
            }
            for method, values in result.items()
        ),
        key=lambda row: row["epe"],
    )
    output = {"ranking": ranking, "results": result}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(ranking[:10], indent=2))


if __name__ == "__main__":
    main()
