"""Measure whether monocular priors contain corrections complementary to SAV.

All affine gauges and blend weights in this probe are fitted with ground truth.
They are oracle diagnostics, not deployable results.  The purpose is to reject
prior branches whose best possible shape correction cannot materially improve
the stereo estimate before implementing a learned arbitration module.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
CLIPS = ("d3_k3", "d4_k3", "d5_k1")
PRIOR_DIRS = {
    "vda": ROOT / "predictions/vda_prior",
    "dares": ROOT / "predictions/dares_prior",
    "da3_joint": ROOT / "predictions/da3_prior",
}


def numeric_key(path: Path) -> int:
    return int(re.findall(r"\d+", path.stem)[-1])


def load_prior(
    directory: Path, shape: tuple[int, int], pattern: str = "frame_*.npy"
) -> np.ndarray:
    paths = sorted(directory.glob(pattern), key=numeric_key)
    frames = []
    for path in paths[:20]:
        frame = np.load(path).astype(np.float32).squeeze()
        frames.append(
            cv2.resize(
                frame, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR
            )
        )
    if len(frames) != 20:
        raise RuntimeError(f"Expected 20 predictions in {directory}")
    return np.stack(frames)


def fit_affine(source: np.ndarray, target: np.ndarray, valid: np.ndarray):
    x = source[valid].astype(np.float64)
    y = target[valid].astype(np.float64)
    design = np.stack((x, np.ones_like(x)), axis=1)
    scale, shift = np.linalg.lstsq(design, y, rcond=None)[0]
    return float(scale), float(shift)


def epe(prediction: np.ndarray, target: np.ndarray, valid: np.ndarray) -> float:
    return float(np.mean(np.abs(prediction[valid] - target[valid])))


def evaluate_clip(clip: str) -> dict:
    cache = torch.load(
        ROOT / "predictions/quad_path_cache/val" / f"{clip}.pt",
        map_location="cpu",
        weights_only=True,
    )
    stereo = cache["center"].float().numpy()
    target = cache["ground_truth"].float().numpy()
    valid = cache["valid"].numpy() & np.isfinite(target) & (target > 0)
    shape = target.shape[-2:]
    output = {"sav_epe": epe(stereo, target, valid), "priors": {}}
    scores = cache["stereo_score"].float().numpy()
    zero_index = int(cache["offsets"].abs().argmin())
    alternative_score = np.max(
        np.concatenate(
            (scores[:, :zero_index], scores[:, zero_index + 1 :]), axis=1
        ),
        axis=1,
    )
    margin = scores[:, zero_index] - alternative_score
    reliable_threshold = np.quantile(margin[valid], 0.8)
    reliable = valid & (margin >= reliable_threshold)

    sources = {
        "vda": load_prior(
            PRIOR_DIRS["vda"] / clip.replace("_", ""), shape
        ),
        "dares": load_prior(
            PRIOR_DIRS["dares"] / clip.replace("_", ""), shape
        ),
        "da3_joint": load_prior(
            PRIOR_DIRS["da3_joint"] / f"joint_{clip.replace('_', '')}", shape
        ),
        "defom": load_prior(
            ROOT / "predictions/defom_middlebury_val" / clip,
            shape,
            "disparity_*.npy",
        ),
    }
    defom_path = sorted(
        (ROOT / "predictions/defom_middlebury_val" / clip).glob(
            "disparity_*.npy"
        ),
        key=numeric_key,
    )[0]
    defom_width = np.load(defom_path, mmap_mode="r").shape[-1]
    sources["defom"] *= float(cache["full_width"]) / defom_width

    for name, source in sources.items():
        if name == "defom":
            aligned = source
            scale, shift = 1.0, 0.0
        else:
            scale, shift = fit_affine(source, target, valid)
            aligned = scale * source + shift

        prior_epe = epe(aligned, target, valid)
        sav_scale, sav_shift = fit_affine(source, stereo, reliable)
        sav_aligned = sav_scale * source + sav_shift
        weights = np.linspace(0.0, 1.0, 21)
        blend_epes = [
            epe((1.0 - weight) * stereo + weight * aligned, target, valid)
            for weight in weights
        ]
        best_index = int(np.argmin(blend_epes))
        stereo_error = np.abs(stereo - target)
        prior_error = np.abs(aligned - target)
        oracle = np.where(prior_error < stereo_error, aligned, stereo)
        output["priors"][name] = {
            "affine_scale": scale,
            "affine_shift": shift,
            "prior_epe": prior_epe,
            "sav_aligned_scale": sav_scale,
            "sav_aligned_shift": sav_shift,
            "sav_aligned_prior_epe": epe(
                sav_aligned, target, valid
            ),
            "best_blend_weight": float(weights[best_index]),
            "best_blend_epe": float(blend_epes[best_index]),
            "pixel_oracle_epe": epe(oracle, target, valid),
            "prior_wins_fraction": float(
                np.mean(prior_error[valid] < stereo_error[valid])
            ),
        }
    return output


def main() -> None:
    clips = {clip: evaluate_clip(clip) for clip in CLIPS}
    macro = {
        name: {
            metric: float(
                np.mean([clips[clip]["priors"][name][metric] for clip in CLIPS])
            )
            for metric in (
                "prior_epe",
                "best_blend_epe",
                "pixel_oracle_epe",
                "prior_wins_fraction",
            )
        }
        for name in clips[CLIPS[0]]["priors"]
    }
    output = {
        "diagnostic_only": True,
        "oracle_warning": "GT fits every affine gauge, blend weight, and selector.",
        "sav_macro_epe": float(np.mean([clips[c]["sav_epe"] for c in CLIPS])),
        "macro": macro,
        "clips": clips,
    }
    path = ROOT / "predictions/prior_complementarity.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
