"""Measure whether IGEV posterior modes complement a SAV prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--igev_dir", type=Path, required=True)
    parser.add_argument("--sav_dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument(
        "--temporal_lambdas",
        type=float,
        nargs="+",
        default=(0.1, 0.5, 1.0),
    )
    return parser.parse_args()


def roc_auc(score: np.ndarray, label: np.ndarray) -> float:
    order = np.argsort(score)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    positive = label.astype(bool)
    positives = int(positive.sum())
    negatives = len(label) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    return float(
        (
            rank[positive].sum()
            - positives * (positives - 1) / 2
        )
        / (positives * negatives)
    )


def main() -> None:
    args = parse_args()
    gt_paths = sorted((args.keyframe_dir / "data/disparity").glob("*.png"))
    igev_paths = sorted(args.igev_dir.glob("disparity_*.npy"))
    sav_paths = sorted(args.sav_dir.glob("disparity_*.npy"))
    posterior_paths = sorted(args.igev_dir.glob("posterior_*.npz"))
    count = min(
        len(gt_paths),
        len(igev_paths),
        len(sav_paths),
        len(posterior_paths),
        args.max_frames,
    )
    if count == 0:
        raise RuntimeError("No paired predictions and posterior files")

    sav_errors, igev_errors, candidate_errors = [], [], []
    sav_prior_errors, igev_prior_errors = [], []
    entropy_values, margin_values, igev_wins = [], [], []
    temporal_previous = {weight: None for weight in args.temporal_lambdas}
    temporal_previous_sav = None
    temporal_errors = {weight: [] for weight in args.temporal_lambdas}
    for gt_path, igev_path, sav_path, posterior_path in zip(
        gt_paths[:count],
        igev_paths[:count],
        sav_paths[:count],
        posterior_paths[:count],
    ):
        target = (
            cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED).astype(np.float32)
            / 128.0
        )
        igev = np.load(igev_path).astype(np.float32).squeeze()
        sav = np.load(sav_path).astype(np.float32).squeeze()
        posterior = np.load(posterior_path)
        candidates = posterior["top_disparity"]
        probabilities = posterior.get("top_probability")
        valid = target > 0
        sav_error = np.abs(sav - target)
        igev_error = np.abs(igev - target)
        candidate_error = np.abs(candidates - target[None]).min(axis=0)
        sav_prior = np.take_along_axis(
            candidates,
            np.abs(candidates - sav[None]).argmin(axis=0)[None],
            axis=0,
        )[0]
        igev_prior = np.take_along_axis(
            candidates,
            np.abs(candidates - igev[None]).argmin(axis=0)[None],
            axis=0,
        )[0]
        sav_errors.append(sav_error[valid])
        igev_errors.append(igev_error[valid])
        candidate_errors.append(candidate_error[valid])
        sav_prior_errors.append(np.abs(sav_prior - target)[valid])
        igev_prior_errors.append(np.abs(igev_prior - target)[valid])
        entropy_values.append(posterior["entropy"][valid])
        margin_values.append(posterior["margin"][valid])
        igev_wins.append((igev_error < sav_error)[valid])
        if probabilities is not None:
            for weight in args.temporal_lambdas:
                if temporal_previous[weight] is None:
                    selected = igev
                else:
                    predicted = (
                        temporal_previous[weight]
                        + sav
                        - temporal_previous_sav
                    )
                    energy = (
                        -np.log(np.maximum(probabilities, 1e-8))
                        + weight * np.abs(candidates - predicted[None])
                    )
                    selected = np.take_along_axis(
                        candidates,
                        energy.argmin(axis=0)[None],
                        axis=0,
                    )[0]
                temporal_previous[weight] = selected
                temporal_errors[weight].append(
                    np.abs(selected - target)[valid]
                )
            temporal_previous_sav = sav

    sav_error = np.concatenate(sav_errors)
    igev_error = np.concatenate(igev_errors)
    candidate_error = np.concatenate(candidate_errors)
    sav_prior_error = np.concatenate(sav_prior_errors)
    igev_prior_error = np.concatenate(igev_prior_errors)
    entropy = np.concatenate(entropy_values)
    margin = np.concatenate(margin_values)
    igev_win = np.concatenate(igev_wins)
    result = {
        "frames": count,
        "pixels": int(len(sav_error)),
        "sav_epe": float(sav_error.mean()),
        "igev_epe": float(igev_error.mean()),
        "posterior_topk_oracle_epe": float(candidate_error.mean()),
        "posterior_topk_recall_1px": float((candidate_error <= 1).mean() * 100),
        "posterior_topk_recall_2px": float((candidate_error <= 2).mean() * 100),
        "sav_prior_topk_epe": float(sav_prior_error.mean()),
        "igev_prior_topk_epe": float(igev_prior_error.mean()),
        "sav_igev_topk_oracle_epe": float(
            np.minimum.reduce((sav_error, igev_error, candidate_error)).mean()
        ),
        "igev_pixel_win_rate": float(igev_win.mean() * 100),
        "low_entropy_igev_win_auc": roc_auc(-entropy, igev_win),
        "posterior_margin_igev_win_auc": roc_auc(margin, igev_win),
    }
    if all(temporal_errors[weight] for weight in args.temporal_lambdas):
        result["temporal_posterior_epe"] = {
            str(weight): float(
                np.concatenate(temporal_errors[weight]).mean()
            )
            for weight in args.temporal_lambdas
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
