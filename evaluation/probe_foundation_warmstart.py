"""Frozen FoundationStereo-to-SAV warm-start accuracy screen."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F


REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECTS_ROOT = REPO_ROOT.parent
FOUNDATION_ROOT = PROJECTS_ROOT / "FoundationStereo"
FOUNDATION_CHECKPOINT = (
    FOUNDATION_ROOT
    / "pretrained_models/11-33-40/model_best_bp2.pth"
)
FOUNDATION_CONFIG = FOUNDATION_CHECKPOINT.parent / "cfg.yaml"
SAV_CHECKPOINT = REPO_ROOT / "checkpoints/StereoAnyVideo_MIX.pth"
SCARED_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared_processed"
)
SEQUENCES = {"d1_k1": (1, 1), "d2_k1": (2, 1), "d5_k2": (5, 2)}
BRANCHES = (
    "sav_native",
    "foundation",
    "foundation_to_sav",
    "sav_to_sav",
)
MAX_FRAMES = 20
WINDOW_SIZE = 5
IMAGE_SIZE = (256, 320)
DISPARITY_SCALE = 128.0
SAV_ITERS = 12
FOUNDATION_ITERS = 32
EXPECTED_FOUNDATION_SHA256 = (
    "8d7850b9dc68d1366722a02a39745704b1db41471211be6abd93ef463727e6be"
)
EXPECTED_SAV_SHA256 = (
    "04a56e5ccc9694429ae1c5f26ff3e926c8e4fb475d06efeb36a10d651422da6a"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("audit", "score", "aggregate"), required=True
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--sequence", choices=tuple(SEQUENCES))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--foundation_root", type=Path, default=FOUNDATION_ROOT
    )
    parser.add_argument(
        "--foundation_checkpoint",
        type=Path,
        default=FOUNDATION_CHECKPOINT,
    )
    parser.add_argument(
        "--sav_checkpoint", type=Path, default=SAV_CHECKPOINT
    )
    args = parser.parse_args()
    if args.mode == "score" and args.sequence is None:
        parser.error("--sequence is required in score mode")
    return args


def sha256_file(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def sequence_paths(
    name: str,
) -> tuple[list[Path], list[Path], list[Path]]:
    dataset_id, keyframe_id = SEQUENCES[name]
    data_dir = (
        SCARED_ROOT
        / f"dataset_{dataset_id}"
        / f"keyframe_{keyframe_id}"
        / "data"
    )
    groups = (
        sorted((data_dir / "left_rectified").glob("*.png"))[:MAX_FRAMES],
        sorted((data_dir / "right_rectified").glob("*.png"))[:MAX_FRAMES],
        sorted((data_dir / "disparity").glob("*.png"))[:MAX_FRAMES],
    )
    if any(len(group) != MAX_FRAMES for group in groups):
        raise RuntimeError(f"{name} requires exactly {MAX_FRAMES} frames")
    return groups


def load_sequence(name: str) -> tuple[torch.Tensor, torch.Tensor]:
    left_paths, right_paths, disparity_paths = sequence_paths(name)
    frames = []
    disparities = []
    for left_path, right_path, disparity_path in zip(
        left_paths, right_paths, disparity_paths
    ):
        pair = []
        for path in (left_path, right_path):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise OSError(path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pair.append(
                torch.from_numpy(np.ascontiguousarray(image))
                .permute(2, 0, 1)
                .float()
            )
        frames.append(torch.stack(pair))
        raw = cv2.imread(str(disparity_path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise OSError(disparity_path)
        disparities.append(
            torch.from_numpy(raw.astype(np.float32) / DISPARITY_SCALE)
        )

    images = F.interpolate(
        torch.stack(frames).flatten(0, 1),
        IMAGE_SIZE,
        mode="bilinear",
        align_corners=False,
    ).unflatten(0, (MAX_FRAMES, 2))
    disparity = torch.stack(disparities)[:, None]
    native_width = disparity.shape[-1]
    native_valid = disparity > 0
    support = F.interpolate(
        native_valid.float(),
        IMAGE_SIZE,
        mode="bilinear",
        align_corners=False,
    )
    canonical = F.interpolate(
        disparity * native_valid,
        IMAGE_SIZE,
        mode="bilinear",
        align_corners=False,
    )
    canonical /= support.clamp_min(1e-6)
    canonical *= IMAGE_SIZE[1] / native_width
    canonical[support <= 0.999] = 0
    return images, canonical


def make_flow_init(disparity: torch.Tensor) -> torch.Tensor:
    if disparity.ndim != 4 or disparity.shape[1] != 1:
        raise ValueError(f"Expected [T,1,H,W], got {tuple(disparity.shape)}")
    flow = torch.cat((disparity, torch.zeros_like(disparity)), dim=1)
    if flow.shape != (disparity.shape[0], 2, *disparity.shape[-2:]):
        raise RuntimeError(f"Invalid flow-init shape: {tuple(flow.shape)}")
    if not torch.equal(flow[:, 0:1], disparity):
        raise RuntimeError("Flow-init x channel changed the initializer")
    if torch.count_nonzero(flow[:, 1:2]):
        raise RuntimeError("Flow-init y channel is not zero")
    return flow


def quarter_flow(flow_init: torch.Tensor) -> torch.Tensor:
    return 0.25 * F.interpolate(
        flow_init,
        (64, 80),
        mode="bilinear",
        align_corners=True,
    )


def right_x_coordinate(
    left_x: torch.Tensor, flow_init: torch.Tensor
) -> torch.Tensor:
    return left_x - quarter_flow(flow_init)[:, 0]


def load_sav(checkpoint: Path, device: torch.device):
    sys.path.insert(0, str(PROJECTS_ROOT))
    from stereoanyvideo.models.core.stereoanyvideo import StereoAnyVideo

    model = StereoAnyVideo(mixed_precision=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = state.get("model", state)
    state = state.get("state_dict", state)
    if next(iter(state)).startswith("module."):
        state = {
            key.removeprefix("module."): value for key, value in state.items()
        }
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"SAV checkpoint mismatch: {incompatible}")
    return model.to(device).eval().requires_grad_(False)


def load_foundation(
    source_root: Path, checkpoint: Path, device: torch.device
):
    source_path = str(source_root.resolve())
    if source_path not in sys.path:
        sys.path.insert(0, source_path)
    from omegaconf import OmegaConf
    from core.foundation_stereo import FoundationStereo

    config = OmegaConf.load(checkpoint.parent / "cfg.yaml")
    model = FoundationStereo(config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    incompatible = model.load_state_dict(state["model"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Foundation checkpoint mismatch: {incompatible}")
    return model.to(device).eval().requires_grad_(False), config


@torch.inference_mode()
def predict_foundation_frames(
    model,
    left: torch.Tensor,
    right: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    from core.utils.utils import InputPadder

    outputs = []
    started = time.perf_counter()
    for frame_left, frame_right in zip(left, right):
        pair_left = frame_left[None].to(device)
        pair_right = frame_right[None].to(device)
        padder = InputPadder(
            pair_left.shape, divis_by=32, force_square=False
        )
        if padder._pad != [0, 0, 0, 0]:
            raise RuntimeError(f"Foundation padding is not zero: {padder._pad}")
        pair_left, pair_right = padder.pad(pair_left, pair_right)
        with torch.autocast("cuda", dtype=torch.float16):
            disparity = model(
                pair_left,
                pair_right,
                iters=FOUNDATION_ITERS,
                test_mode=True,
            )
        outputs.append(padder.unpad(disparity.float()))
    torch.cuda.synchronize(device)
    return torch.cat(outputs), time.perf_counter() - started


@torch.inference_mode()
def predict_sav_window(
    model,
    left: torch.Tensor,
    right: torch.Tensor,
    device: torch.device,
    flow_init: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    started = time.perf_counter()
    with torch.autocast("cuda", enabled=False):
        signed = model(
            left[None].to(device),
            right[None].to(device),
            flow_init=None if flow_init is None else flow_init.to(device),
            iters=SAV_ITERS,
            test_mode=True,
        )[:, 0]
    torch.cuda.synchronize(device)
    return signed.abs().float(), time.perf_counter() - started


@torch.inference_mode()
def predict_four_branches(
    sav,
    foundation,
    window: torch.Tensor,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    left = window[:, 0]
    right = window[:, 1]
    native, native_time = predict_sav_window(sav, left, right, device)
    foundation_disp, foundation_time = predict_foundation_frames(
        foundation, left, right, device
    )
    foundation_flow = make_flow_init(foundation_disp.detach())
    foundation_to_sav, foundation_refine_time = predict_sav_window(
        sav, left, right, device, foundation_flow
    )
    self_flow = make_flow_init(native.detach())
    sav_to_sav, self_refine_time = predict_sav_window(
        sav, left, right, device, self_flow
    )
    predictions = {
        "sav_native": native,
        "foundation": foundation_disp,
        "foundation_to_sav": foundation_to_sav,
        "sav_to_sav": sav_to_sav,
    }
    times = {
        "sav_native_seconds": native_time,
        "foundation_initializer_seconds": foundation_time,
        "foundation_refiner_seconds": foundation_refine_time,
        "foundation_to_sav_seconds": (
            foundation_time + foundation_refine_time
        ),
        "self_refiner_seconds": self_refine_time,
        "sav_to_sav_seconds": native_time + self_refine_time,
    }
    return predictions, times


def frame_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> dict[str, float]:
    error = prediction[valid] - target[valid]
    absolute = error.abs()
    return {
        "epe": float(absolute.mean()),
        "bad1_pct": float((absolute > 1).float().mean() * 100),
        "bad2_pct": float((absolute > 2).float().mean() * 100),
        "bad3_pct": float((absolute > 3).float().mean() * 100),
        "bias": float(error.mean()),
        "median_abs_error": float(absolute.median()),
        "pixels": int(valid.sum()),
    }


def window_metrics(
    predictions: dict[str, torch.Tensor], target: torch.Tensor
) -> dict[str, dict[str, Any]]:
    valid = target > 0
    for branch, prediction in predictions.items():
        if prediction.shape != target.shape:
            raise RuntimeError(
                f"{branch} shape {prediction.shape} != target {target.shape}"
            )
        if not torch.isfinite(prediction[valid]).all():
            raise RuntimeError(f"{branch} is nonfinite on GT-valid pixels")

    result = {}
    spatial_keys = (
        "epe",
        "bad1_pct",
        "bad2_pct",
        "bad3_pct",
        "bias",
        "median_abs_error",
    )
    for branch, prediction in predictions.items():
        per_frame = [
            frame_metrics(prediction[index], target[index], valid[index])
            for index in range(WINDOW_SIZE)
        ]
        transitions = []
        for index in range(1, WINDOW_SIZE):
            pair_valid = valid[index - 1] & valid[index]
            predicted_change = (
                prediction[index][pair_valid]
                - prediction[index - 1][pair_valid]
            )
            target_change = (
                target[index][pair_valid] - target[index - 1][pair_valid]
            )
            transitions.append(
                float((predicted_change - target_change).abs().mean())
            )
        summary = {
            key: float(np.mean([row[key] for row in per_frame]))
            for key in spatial_keys
        }
        summary["tce"] = float(np.mean(transitions))
        result[branch] = {
            "summary": summary,
            "per_frame": per_frame,
            "per_transition_tce": transitions,
        }
    return result


def source_hashes(
    foundation_root: Path,
) -> dict[str, str]:
    files = {
        "probe": Path(__file__).resolve(),
        "sav_core": REPO_ROOT / "models/core/stereoanyvideo.py",
        "sav_corr": REPO_ROOT / "models/core/corr.py",
        "sav_utils": REPO_ROOT / "models/core/utils/utils.py",
        "foundation_model": foundation_root / "core/foundation_stereo.py",
        "foundation_geometry": foundation_root / "core/geometry.py",
        "foundation_utils": foundation_root / "core/utils/utils.py",
        "foundation_config": (
            foundation_root / "pretrained_models/11-33-40/cfg.yaml"
        ),
    }
    return {name: sha256_file(path) for name, path in files.items()}


def manifest(
    args: argparse.Namespace, selected_sequences: list[str]
) -> dict[str, Any]:
    frame_lists = {
        name: [
            [str(path) for path in group] for group in sequence_paths(name)
        ]
        for name in selected_sequences
    }
    return {
        "mode": args.mode,
        "sequence": args.sequence,
        "device": args.device,
        "protocol": {
            "sequences": selected_sequences,
            "frames": MAX_FRAMES,
            "window_size": WINDOW_SIZE,
            "image_size": list(IMAGE_SIZE),
            "branches": list(BRANCHES),
            "iterations": {
                "sav_native": {"1/16": 6, "1/8": 6, "1/4": 12},
                "foundation": {"full": 32},
                "foundation_to_sav": {
                    "foundation": 32,
                    "sav_1/4": 12,
                },
                "sav_to_sav": {
                    "sav_native": "6+6+12",
                    "sav_1/4": 12,
                },
            },
            "flow": (
                "cat([d,0],dim=1); 0.25*bilinear to 64x80 "
                "align_corners=True; AAPC coords-flow"
            ),
            "sav_output": "abs(signed flow_up[:,0])",
            "gt": (
                "masked bilinear to 256x320 align_corners=False; "
                "scale 320/native_width; zero where support<=0.999"
            ),
            "valid": (
                "fail if any prediction nonfinite on GT>0; "
                "otherwise common mask is GT>0"
            ),
            "metrics": {
                "epe": "mean(abs(prediction-GT))",
                "bad_k": "mean(abs(prediction-GT)>k)*100",
                "bias": "mean(prediction-GT)",
                "median": "median(abs(prediction-GT))",
                "tce": (
                    "within-window adjacent GT-mask intersection mean "
                    "abs((pred_t-pred_t-1)-(GT_t-GT_t-1))"
                ),
            },
            "precision": {
                "foundation": "float32 weights/input; CUDA float16 autocast",
                "sav_and_scoring": "float32 autocast disabled",
            },
            "data_scope": "training only; d8/d9 prohibited",
        },
        "artifacts": {
            "foundation_root": str(args.foundation_root.resolve()),
            "foundation_commit": "6e8806816b533e4d13ddbb95ffa907b797060a62",
            "foundation_checkpoint": str(
                args.foundation_checkpoint.resolve()
            ),
            "foundation_checkpoint_sha256": EXPECTED_FOUNDATION_SHA256,
            "sav_checkpoint": str(args.sav_checkpoint.resolve()),
            "sav_checkpoint_sha256": EXPECTED_SAV_SHA256,
            "source_sha256": source_hashes(args.foundation_root),
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(torch.device(args.device)),
        },
        "frame_lists": frame_lists,
        "frame_lists_sha256": sha256_json(frame_lists),
    }


def run_audit(args: argparse.Namespace, frozen: dict[str, Any]) -> None:
    device = torch.device(args.device)
    hashes = {
        "foundation": (
            sha256_file(args.foundation_checkpoint)
            == EXPECTED_FOUNDATION_SHA256
        ),
        "sav": sha256_file(args.sav_checkpoint) == EXPECTED_SAV_SHA256,
    }
    sav = load_sav(args.sav_checkpoint, device)
    foundation, config = load_foundation(
        args.foundation_root, args.foundation_checkpoint, device
    )
    images, target = load_sequence("d1_k1")
    window = images[:WINDOW_SIZE]

    first_a, _ = predict_foundation_frames(
        foundation, window[:1, 0], window[:1, 1], device
    )
    first_b, _ = predict_foundation_frames(
        foundation, window[:1, 0], window[:1, 1], device
    )
    deterministic_max_abs = float((first_a - first_b).abs().max())

    synthetic = torch.full((1, 1, 256, 320), 8.0, device=device)
    synthetic_flow = make_flow_init(synthetic)
    left_x = torch.full((1, 64, 80), 10.0, device=device)
    synthetic_right_x = right_x_coordinate(left_x, synthetic_flow)
    sign_scale_max_abs = float((synthetic_right_x - 8.0).abs().max())

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    predictions, times = predict_four_branches(
        sav, foundation, window, device
    )
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    peak_bytes = torch.cuda.max_memory_allocated(device)
    target_window = target[:WINDOW_SIZE].to(device)
    finite = all(
        bool(torch.isfinite(value[target_window > 0]).all())
        for value in predictions.values()
    )
    nonnegative_foundation = bool(
        (predictions["foundation"][target_window > 0] >= 0).all()
    )
    expected_shapes = all(
        value.shape == (WINDOW_SIZE, 1, *IMAGE_SIZE)
        for value in predictions.values()
    )
    checks = {
        "checkpoint_hashes": all(hashes.values()),
        "strict_loads": True,
        "official_config": (
            int(config.valid_iters) == FOUNDATION_ITERS
            and int(config.max_disp) == 416
            and str(config.vit_size) == "vits"
        ),
        "zero_foundation_padding": True,
        "foundation_deterministic_exact": deterministic_max_abs == 0.0,
        "sign_and_scale_exact": sign_scale_max_abs == 0.0,
        "all_outputs_finite_on_gt": finite,
        "foundation_nonnegative_on_gt": nonnegative_foundation,
        "output_shapes": expected_shapes,
        "four_branch_t5_fits_a100_40gb": peak_bytes < 40 * 1024**3,
    }
    output = {
        "manifest_sha256": sha256_json(frozen),
        "passed": all(checks.values()),
        "checks": checks,
        "measurements": {
            "checkpoint_hashes": hashes,
            "deterministic_max_abs": deterministic_max_abs,
            "sign_scale_max_abs": sign_scale_max_abs,
            "foundation_min_gt": float(
                predictions["foundation"][target_window > 0].min()
            ),
            "shapes": {
                key: list(value.shape)
                for key, value in predictions.items()
            },
            "branch_times": times,
            "four_branch_elapsed_seconds": elapsed,
            "peak_allocated_bytes": peak_bytes,
        },
    }
    write_json(args.output_dir / "prelaunch_audit.json", output)
    if not output["passed"]:
        raise RuntimeError("Foundation warm-start structural audit failed")
    print(json.dumps(output, indent=2, sort_keys=True))


def run_score(args: argparse.Namespace, frozen: dict[str, Any]) -> None:
    audit = json.loads(
        (args.output_dir / "prelaunch_audit.json").read_text()
    )
    if not audit["passed"]:
        raise RuntimeError("Scoring prohibited because prelaunch did not pass")
    device = torch.device(args.device)
    images, target = load_sequence(args.sequence)
    sav = load_sav(args.sav_checkpoint, device)
    foundation, _ = load_foundation(
        args.foundation_root, args.foundation_checkpoint, device
    )
    windows = []
    for start in range(0, MAX_FRAMES, WINDOW_SIZE):
        end = start + WINDOW_SIZE
        predictions, times = predict_four_branches(
            sav, foundation, images[start:end], device
        )
        metrics = window_metrics(
            predictions, target[start:end].to(device)
        )
        windows.append(
            {
                "start_frame": start,
                "end_frame_exclusive": end,
                "metrics": metrics,
                "times": times,
            }
        )
    metric_keys = (
        "epe",
        "bad1_pct",
        "bad2_pct",
        "bad3_pct",
        "bias",
        "median_abs_error",
        "tce",
    )
    sequence_mean = {
        branch: {
            key: float(
                np.mean(
                    [
                        row["metrics"][branch]["summary"][key]
                        for row in windows
                    ]
                )
            )
            for key in metric_keys
        }
        for branch in BRANCHES
    }
    output = {
        "manifest_sha256": sha256_json(frozen),
        "sequence": args.sequence,
        "sequence_mean": sequence_mean,
        "windows": windows,
    }
    write_json(args.output_dir / f"{args.sequence}.json", output)
    print(json.dumps(output, indent=2, sort_keys=True))


def run_aggregate(args: argparse.Namespace, frozen: dict[str, Any]) -> None:
    results = {
        name: json.loads((args.output_dir / f"{name}.json").read_text())
        for name in SEQUENCES
    }
    metric_keys = (
        "epe",
        "bad1_pct",
        "bad2_pct",
        "bad3_pct",
        "bias",
        "median_abs_error",
        "tce",
    )
    macro = {
        branch: {
            key: float(
                np.mean(
                    [
                        results[name]["sequence_mean"][branch][key]
                        for name in SEQUENCES
                    ]
                )
            )
            for key in metric_keys
        }
        for branch in BRANCHES
    }
    paired_sequences = {}
    for name in SEQUENCES:
        means = results[name]["sequence_mean"]
        paired_sequences[name] = {
            "f2s_vs_native_epe": (
                means["foundation_to_sav"]["epe"]
                - means["sav_native"]["epe"]
            ),
            "f2s_vs_self_epe": (
                means["foundation_to_sav"]["epe"]
                - means["sav_to_sav"]["epe"]
            ),
            "beats_both": (
                means["foundation_to_sav"]["epe"]
                < means["sav_native"]["epe"]
                and means["foundation_to_sav"]["epe"]
                < means["sav_to_sav"]["epe"]
            ),
        }
    gates = {
        "macro_epe_5pct_below_native": (
            macro["foundation_to_sav"]["epe"]
            <= 0.95 * macro["sav_native"]["epe"]
        ),
        "bad2_below_and_tce_within_1pct_native": (
            macro["foundation_to_sav"]["bad2_pct"]
            < macro["sav_native"]["bad2_pct"]
            and macro["foundation_to_sav"]["tce"]
            <= 1.01 * macro["sav_native"]["tce"]
        ),
        "beats_native_and_self_on_at_least_two_sequences": (
            sum(row["beats_both"] for row in paired_sequences.values()) >= 2
        ),
        "macro_epe_3pct_below_self": (
            macro["foundation_to_sav"]["epe"]
            <= 0.97 * macro["sav_to_sav"]["epe"]
        ),
        "macro_epe_below_foundation": (
            macro["foundation_to_sav"]["epe"]
            < macro["foundation"]["epe"]
        ),
    }
    output = {
        "manifest_sha256": sha256_json(frozen),
        "macro": macro,
        "paired_sequences": paired_sequences,
        "gates": gates,
        "passed": all(gates.values()),
        "scope": (
            "Failure closes fixed small Foundation checkpoint/32 updates/"
            "canonical [d,0]/SAV 12-fine direct composition."
        ),
    }
    write_json(args.output_dir / "frozen_screen_summary.json", output)
    print(json.dumps(output, indent=2, sort_keys=True))


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected = [args.sequence] if args.sequence else list(SEQUENCES)
    frozen = manifest(args, selected)
    write_json(
        args.output_dir
        / f"manifest_{args.mode}_{args.sequence or 'all'}.json",
        frozen,
    )
    if args.mode == "audit":
        run_audit(args, frozen)
    elif args.mode == "score":
        run_score(args, frozen)
    else:
        run_aggregate(args, frozen)


if __name__ == "__main__":
    main()

