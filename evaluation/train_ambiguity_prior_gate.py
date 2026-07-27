"""Train a constrained gate between SAV disparity and a DARES shape prior.

The predictor can only move along the line segment from the frozen SAV output
to a DARES prior aligned on high-confidence stereo pixels.  The small gate sees
candidate ambiguity, prior disagreement, and temporal disagreement.  It cannot
invent an unconstrained disparity residual.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[1]
TRAIN_CLIPS = (
    "d1_k1 d1_k2 d1_k3 d2_k1 d2_k2 d2_k3 d2_k4 "
    "d3_k1 d3_k2 d3_k4 d4_k1 d4_k2 d4_k4 "
    "d5_k2 d5_k3 d5_k4"
).split()
VAL_CLIPS = "d3_k3 d4_k3 d5_k1".split()
CONFIRM_CLIPS = "d6_k1 d6_k2 d6_k3 d6_k4 d7_k1 d7_k2 d7_k3 d7_k4".split()
TEST_CLIPS = "d8_k0 d8_k1 d8_k2 d8_k3 d9_k0 d9_k1 d9_k2 d9_k3".split()
CONSENSUS_DEADZONE = 0.01


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch_size", type=int, default=65536)
    parser.add_argument("--samples_per_train_clip", type=int, default=40000)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def numeric_key(path: Path) -> int:
    return int(re.findall(r"\d+", path.stem)[-1])


def load_prior(directory: Path, shape: tuple[int, int]) -> np.ndarray:
    paths = sorted(directory.glob("frame_*.npy"), key=numeric_key)
    if len(paths) < 20:
        raise RuntimeError(f"Expected 20 DARES maps in {directory}")
    frames = []
    for path in paths[:20]:
        frame = np.load(path).astype(np.float32).squeeze()
        frames.append(
            cv2.resize(
                frame, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR
            )
        )
    return np.stack(frames)


def fit_affine(source: np.ndarray, target: np.ndarray, mask: np.ndarray):
    x = source[mask].astype(np.float64)
    y = target[mask].astype(np.float64)
    design = np.stack((x, np.ones_like(x)), axis=1)
    scale, shift = np.linalg.lstsq(design, y, rcond=None)[0]
    return float(scale), float(shift)


def spatial_gradient(value: np.ndarray) -> np.ndarray:
    dx = np.diff(value, axis=2, prepend=value[:, :, :1])
    dy = np.diff(value, axis=1, prepend=value[:, :1, :])
    return np.sqrt(dx * dx + dy * dy)


def load_clip(clip: str, split: str):
    cache = torch.load(
        ROOT / "predictions/quad_path_cache" / split / f"{clip}.pt",
        map_location="cpu",
        weights_only=True,
    )
    stereo = cache["center"].float().numpy()
    target = cache["ground_truth"].float().numpy()
    valid = cache["valid"].numpy() & np.isfinite(target) & (target > 0)
    scores = cache["stereo_score"].float().numpy()
    zero_index = int(cache["offsets"].abs().argmin())
    score_mean = scores.mean(axis=1)
    score_std = scores.std(axis=1) + 1e-4
    alternative = np.max(
        np.concatenate(
            (scores[:, :zero_index], scores[:, zero_index + 1 :]), axis=1
        ),
        axis=1,
    )
    margin_z = (scores[:, zero_index] - alternative) / score_std
    anchor_z = (scores[:, zero_index] - score_mean) / score_std
    logits = (scores - score_mean[:, None]) / score_std[:, None]
    probability = np.exp(logits - logits.max(axis=1, keepdims=True))
    probability /= probability.sum(axis=1, keepdims=True)
    entropy = -np.sum(
        probability * np.log(np.maximum(probability, 1e-8)), axis=1
    ) / np.log(scores.shape[1])

    prior_root = (
        ROOT / "predictions/dares_prior/train"
        if split in ("train", "confirm")
        else (
            ROOT / "predictions/dares_prior/test"
            if split == "test"
            else ROOT / "predictions/dares_prior"
        )
    )
    prior_name = (
        clip
        if split in ("train", "confirm", "test")
        else clip.replace("_", "")
    )
    prior = load_prior(prior_root / prior_name, target.shape[-2:])
    defom_root = (
        ROOT / "predictions/defom_middlebury_train"
        if split in ("train", "confirm")
        else (
            ROOT / "predictions/defom_middlebury_test"
            if split == "test"
            else ROOT / "predictions/defom_middlebury_val"
        )
    )
    defom_paths = sorted(
        (defom_root / clip).glob("disparity_*.npy"), key=numeric_key
    )
    if len(defom_paths) < 20:
        raise RuntimeError(f"Expected 20 DEFOM maps in {defom_root / clip}")
    defom_frames = []
    for path in defom_paths[:20]:
        frame = np.load(path).astype(np.float32).squeeze()
        value_scale = float(cache["full_width"]) / frame.shape[1]
        defom_frames.append(
            cv2.resize(
                frame,
                (target.shape[2], target.shape[1]),
                interpolation=cv2.INTER_LINEAR,
            )
            * value_scale
        )
    defom = np.stack(defom_frames)
    stereo_disagreement = np.abs(defom - stereo)
    threshold = np.quantile(stereo_disagreement[valid], 0.2)
    reliable = valid & (stereo_disagreement <= threshold)
    consensus = 0.5 * (stereo + defom)
    scale, shift = fit_affine(prior, consensus, reliable)
    prior = scale * prior + shift

    disparity_scale = np.median(np.abs(stereo[valid])) + 1e-4
    disagreement = (prior - stereo) / disparity_scale
    offsets = cache["offsets"].float().numpy()
    offset_step = float(offsets[1] - offsets[0])
    prior_position = (prior - stereo - offsets[0]) / offset_step
    prior_inside = (prior_position >= 0) & (
        prior_position <= len(offsets) - 1
    )
    lower = np.clip(
        np.floor(prior_position).astype(np.int64), 0, len(offsets) - 1
    )
    upper = np.clip(lower + 1, 0, len(offsets) - 1)
    fraction = np.clip(prior_position - lower, 0, 1)
    lower_score = np.take_along_axis(scores, lower[:, None], axis=1)[:, 0]
    upper_score = np.take_along_axis(scores, upper[:, None], axis=1)[:, 0]
    prior_score = (1 - fraction) * lower_score + fraction * upper_score
    prior_support = (
        prior_score - scores[:, zero_index]
    ) / score_std
    prior_support = np.where(prior_inside, prior_support, -4.0)
    temporal_disagreement = np.diff(
        disagreement, axis=0, prepend=disagreement[:1]
    )
    edge_disagreement = (
        spatial_gradient(prior) - spatial_gradient(stereo)
    ) / disparity_scale
    clip_positive_margin = np.full_like(
        stereo, np.mean(margin_z[valid] > 0), dtype=np.float32
    )
    features = np.stack(
        (
            margin_z,
            anchor_z,
            entropy,
            disagreement,
            np.abs(disagreement),
            temporal_disagreement,
            np.abs(temporal_disagreement),
            edge_disagreement,
            clip_positive_margin,
            prior_support,
            prior_inside.astype(np.float32),
            stereo_disagreement / disparity_scale,
        ),
        axis=-1,
    ).astype(np.float32)
    return {
        "features": features[valid],
        "stereo": stereo[valid].astype(np.float32),
        "prior": prior[valid].astype(np.float32),
        "target": target[valid].astype(np.float32),
        "clip_reliability": float(np.mean(margin_z[valid] > 0)),
        "clip_stereo_disagreement": float(
            np.mean(stereo_disagreement[valid]) / disparity_scale
        ),
        "alignment": {"scale": scale, "shift": shift},
    }


class Gate(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.GELU(),
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.layers(features)).squeeze(-1)


def metrics(prediction, target):
    error = (prediction - target).abs()
    return {
        "epe": float(error.mean()),
        "bad2": float((error > 2).float().mean() * 100),
    }


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_parts = []
    clip_reliabilities = []
    clip_optimal_alphas = []
    for clip in TRAIN_CLIPS:
        part = load_clip(clip, "train")
        alpha_grid = np.linspace(0.0, 1.0, 101)
        alpha_errors = [
            np.mean(
                np.abs(
                    part["stereo"]
                    + alpha * (part["prior"] - part["stereo"])
                    - part["target"]
                )
            )
            for alpha in alpha_grid
        ]
        clip_reliabilities.append(part["clip_stereo_disagreement"])
        clip_optimal_alphas.append(
            float(alpha_grid[int(np.argmin(alpha_errors))])
        )
        count = min(args.samples_per_train_clip, len(part["target"]))
        indices = np.random.choice(len(part["target"]), count, replace=False)
        train_parts.append(
            {
                key: value[indices]
                for key, value in part.items()
                if key in ("features", "stereo", "prior", "target")
            }
        )
    clip_input = np.maximum(
        np.square(np.asarray(clip_reliabilities)) - CONSENSUS_DEADZONE**2,
        0.0,
    )
    clip_target = np.asarray(clip_optimal_alphas)
    clip_intercept = 0.0
    clip_slope = max(
        float(np.dot(clip_input, clip_target) / np.dot(clip_input, clip_input)),
        0.0,
    )
    train = {
        key: torch.from_numpy(
            np.concatenate([part[key] for part in train_parts])
        ).cuda()
        for key in ("features", "stereo", "prior", "target")
    }
    feature_mean = train["features"].mean(dim=0)
    feature_std = train["features"].std(dim=0).clamp_min(1e-4)
    train["features"] = (
        train["features"] - feature_mean
    ) / feature_std

    model = Gate(train["features"].shape[1]).cuda()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3, weight_decay=1e-4
    )
    for step in range(args.steps):
        indices = torch.randint(
            len(train["target"]),
            (args.batch_size,),
            device="cuda",
        )
        alpha = model(train["features"][indices])
        prediction = train["stereo"][indices] + alpha * (
            train["prior"][indices] - train["stereo"][indices]
        )
        loss = (prediction - train["target"][indices]).abs().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    evaluations = {}
    with torch.inference_mode():
        for split, clips in (
            ("val", VAL_CLIPS),
            ("confirm", CONFIRM_CLIPS),
            ("test", TEST_CLIPS),
        ):
            split_results = {}
            for clip in clips:
                part = load_clip(clip, split)
                features = torch.from_numpy(part["features"]).cuda()
                features = (features - feature_mean) / feature_std
                stereo = torch.from_numpy(part["stereo"]).cuda()
                prior = torch.from_numpy(part["prior"]).cuda()
                target = torch.from_numpy(part["target"]).cuda()
                alpha = model(features)
                prediction = stereo + alpha * (prior - stereo)
                clip_alpha = float(
                    np.clip(
                        clip_intercept
                        + clip_slope
                        * max(
                            part["clip_stereo_disagreement"] ** 2
                            - CONSENSUS_DEADZONE**2,
                            0.0,
                        ),
                        0.0,
                        1.0,
                    )
                )
                clip_prediction = stereo + clip_alpha * (prior - stereo)
                split_results[clip] = {
                    "sav": metrics(stereo, target),
                    "aligned_dares": metrics(prior, target),
                    "gate": metrics(prediction, target),
                    "monotone_clip_gate": metrics(clip_prediction, target),
                    "alpha_mean": float(alpha.mean()),
                    "alpha_std": float(alpha.std()),
                    "clip_alpha": clip_alpha,
                    "clip_reliability": part["clip_reliability"],
                    "clip_stereo_disagreement": part[
                        "clip_stereo_disagreement"
                    ],
                    "alignment": part["alignment"],
                }
            evaluations[split] = split_results

    def aggregate(rows, clips):
        return {
            method: {
                metric: float(
                    np.mean([rows[clip][method][metric] for clip in clips])
                )
                for metric in ("epe", "bad2")
            }
            for method in (
                "sav",
                "aligned_dares",
                "gate",
                "monotone_clip_gate",
            )
        }

    output = {
        "seed": args.seed,
        "steps": args.steps,
        "train_clips": TRAIN_CLIPS,
        "validation_clips": VAL_CLIPS,
        "confirmation_clips": CONFIRM_CLIPS,
        "test_clips": TEST_CLIPS,
        "monotone_clip_fit": {
            "intercept": clip_intercept,
            "slope": clip_slope,
            "input": "squared_mean_normalized_sav_defom_disagreement",
            "consensus_deadzone": CONSENSUS_DEADZONE,
            "train_disagreement": clip_reliabilities,
            "train_optimal_alpha": clip_optimal_alphas,
        },
        "validation": evaluations["val"],
        "confirmation": evaluations["confirm"],
        "test": evaluations["test"],
        "macro": aggregate(evaluations["val"], VAL_CLIPS),
        "confirmation_macro": aggregate(
            evaluations["confirm"], CONFIRM_CLIPS
        ),
        "test_macro": aggregate(evaluations["test"], TEST_CLIPS),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    checkpoint = args.output.with_suffix(".pth")
    torch.save(
        {
            "model": model.state_dict(),
            "feature_mean": feature_mean.cpu(),
            "feature_std": feature_std.cpu(),
        },
        checkpoint,
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
