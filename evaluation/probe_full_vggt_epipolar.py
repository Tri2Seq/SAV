"""Frozen full-VGGT epipolar separability screen on training sequences only."""

from __future__ import annotations

import argparse
import contextlib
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
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
SCARED_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared_processed"
)
VGGT_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/vggt"
)
VGGT_CHECKPOINT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/weights/vggt/model.pt"
)
SAV_CHECKPOINT = REPO_ROOT / "checkpoints/StereoAnyVideo_MIX.pth"
SEQUENCES = {"d1_k1": (1, 1), "d2_k1": (2, 1), "d5_k2": (5, 2)}
OFFSETS = (-4, -2, -1, 0, 1, 2, 4)
ZERO_INDEX = OFFSETS.index(0)
MAX_FRAMES = 20
WINDOW_SIZE = 5
CANONICAL_SIZE = (256, 320)
FEATURE_SIZE = (64, 80)
DISPARITY_SCALE = 128.0
EPSILON = 1e-6
EXPECTED_VGGT_SHA256 = (
    "d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0"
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
    parser.add_argument("--vggt_root", type=Path, default=VGGT_ROOT)
    parser.add_argument(
        "--vggt_checkpoint", type=Path, default=VGGT_CHECKPOINT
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
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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
    left = sorted((data_dir / "left_rectified").glob("*.png"))[:MAX_FRAMES]
    right = sorted((data_dir / "right_rectified").glob("*.png"))[:MAX_FRAMES]
    disparity = sorted((data_dir / "disparity").glob("*.png"))[:MAX_FRAMES]
    if not (len(left) == len(right) == len(disparity) == MAX_FRAMES):
        raise RuntimeError(f"{name} does not contain {MAX_FRAMES} frames")
    return left, right, disparity


def load_canonical_sequence(
    name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    left_paths, right_paths, disparity_paths = sequence_paths(name)
    images = []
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
        images.append(torch.stack(pair))
        raw = cv2.imread(str(disparity_path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise OSError(disparity_path)
        disparities.append(
            torch.from_numpy(raw.astype(np.float32) / DISPARITY_SCALE)
        )

    images_tensor = torch.stack(images)
    disparity = torch.stack(disparities)[:, None]
    native_height, native_width = disparity.shape[-2:]
    images_tensor = F.interpolate(
        images_tensor.flatten(0, 1),
        CANONICAL_SIZE,
        mode="bilinear",
        align_corners=False,
    ).unflatten(0, (MAX_FRAMES, 2))
    valid = disparity > 0
    support = F.interpolate(
        valid.float(),
        CANONICAL_SIZE,
        mode="bilinear",
        align_corners=False,
    )
    disparity = F.interpolate(
        disparity * valid,
        CANONICAL_SIZE,
        mode="bilinear",
        align_corners=False,
    ) / support.clamp_min(EPSILON)
    disparity *= CANONICAL_SIZE[1] / native_width
    return images_tensor, disparity[:, 0], (support[:, 0] > 0.999)


def scorer_geometry(
    disparity: torch.Tensor,
    valid: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    disparity64 = F.interpolate(
        disparity[:, None].to(device),
        FEATURE_SIZE,
        mode="bilinear",
        align_corners=False,
    )[:, 0]
    disparity64 *= FEATURE_SIZE[1] / CANONICAL_SIZE[1]
    valid64 = (
        F.interpolate(
            valid[:, None].float().to(device),
            FEATURE_SIZE,
            mode="nearest",
        )[:, 0]
        > 0.5
    )
    yy, xx = torch.meshgrid(
        torch.arange(FEATURE_SIZE[0], device=device),
        torch.arange(FEATURE_SIZE[1], device=device),
        indexing="ij",
    )
    offsets = disparity64.new_tensor(OFFSETS)
    offsets *= FEATURE_SIZE[1] / CANONICAL_SIZE[1]
    candidate_x = (
        xx[None, None]
        - disparity64[:, None]
        - offsets[None, :, None, None]
    )
    mask = valid64
    mask &= (candidate_x >= 0).all(dim=1)
    mask &= (candidate_x <= FEATURE_SIZE[1] - 1).all(dim=1)
    candidate_y = yy[None, None].expand_as(candidate_x)
    grid = torch.stack(
        (
            2 * candidate_x / (FEATURE_SIZE[1] - 1) - 1,
            2 * candidate_y / (FEATURE_SIZE[0] - 1) - 1,
        ),
        dim=-1,
    )
    return grid, mask


def ranking_credits(scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    positive = scores[:, ZERO_INDEX]
    greater = (scores > positive[:, None]).sum(dim=1)
    equal = (scores == positive[:, None]).sum(dim=1)
    top1 = torch.where(
        greater == 0,
        equal.float().reciprocal(),
        torch.zeros_like(equal, dtype=torch.float32),
    )
    remaining = (2 - greater).clamp_min(0).float()
    top2 = torch.minimum(
        torch.ones_like(remaining), remaining / equal.float()
    )
    return top1, top2


@torch.inference_mode()
def score_candidates(
    left: torch.Tensor,
    right: torch.Tensor,
    grid: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float]:
    if left.shape != right.shape or left.shape[1:] != (32, 64, 80):
        raise ValueError(
            f"Expected matched [T,32,64,80], got {left.shape}, {right.shape}"
        )
    frames = left.shape[0]
    right_bank = right[:, None].expand(
        -1, len(OFFSETS), -1, -1, -1
    )
    sampled_raw = F.grid_sample(
        right_bank.flatten(0, 1),
        grid.flatten(0, 1),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).unflatten(0, (frames, len(OFFSETS)))
    sampled = F.normalize(sampled_raw, dim=2, eps=EPSILON)
    normalized_left = F.normalize(left, dim=1, eps=EPSILON)
    scores = (normalized_left[:, None] * sampled).sum(dim=2)
    top1, top2 = ranking_credits(scores)
    positive = scores[:, ZERO_INDEX]
    negatives = torch.cat(
        (scores[:, :ZERO_INDEX], scores[:, ZERO_INDEX + 1 :]), dim=1
    )
    pairwise = (
        (positive[:, None] > negatives).float()
        + 0.5 * (positive[:, None] == negatives).float()
    ).mean(dim=1)
    margin = positive - negatives.max(dim=1).values
    return {
        "pixels": int(mask.sum()),
        "top1_pct": float(top1[mask].mean() * 100),
        "top2_pct": float(top2[mask].mean() * 100),
        "pairwise_pct": float(pairwise[mask].mean() * 100),
        "margin": float(margin[mask].mean()),
    }


def load_sav_depthnet(
    checkpoint: Path, device: torch.device
) -> nn.Module:
    sys.path.insert(0, str(REPO_ROOT.parent))
    from stereoanyvideo.models.core.stereoanyvideo import StereoAnyVideo

    model = StereoAnyVideo(mixed_precision=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = state.get("model", state)
    if next(iter(state)).startswith("module."):
        state = {
            key.removeprefix("module."): value for key, value in state.items()
        }
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"SAV checkpoint mismatch: {incompatible}")
    depthnet = model.depthnet
    depthnet.eval().requires_grad_(False)
    depthnet.to(device)
    return depthnet


@torch.inference_mode()
def extract_vda(
    depthnet: nn.Module,
    images: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    images = images.to(device)
    mean = images.new_tensor([0.485, 0.456, 0.406]).view(
        1, 1, 3, 1, 1
    )
    std = images.new_tensor([0.229, 0.224, 0.225]).view(
        1, 1, 3, 1, 1
    )
    normalized = (images[None] / 255 - mean) / std
    views = []
    with torch.autocast("cuda", enabled=False):
        for view_index in range(2):
            windows = []
            for start in range(0, MAX_FRAMES, WINDOW_SIZE):
                window = normalized[
                    :, start : start + WINDOW_SIZE, view_index
                ]
                windows.append(depthnet(window)[0].float())
            views.append(torch.cat(windows))
    return views[0], views[1]


class FullVGGTExtractor:
    def __init__(
        self,
        source_root: Path,
        checkpoint: Path,
        attachment: nn.Conv2d,
        device: torch.device,
    ) -> None:
        source_path = str(source_root.resolve())
        if source_path not in sys.path:
            sys.path.insert(0, source_path)
        from vggt.models.vggt import VGGT

        model = VGGT()
        state = torch.load(
            checkpoint, map_location="cpu", weights_only=True, mmap=True
        )
        state = state.get("model", state)
        incompatible = model.load_state_dict(state, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(f"VGGT checkpoint mismatch: {incompatible}")
        model.camera_head = None
        model.point_head = None
        model.track_head = None
        model.eval().requires_grad_(False)
        model.to(device)
        self.model = model
        self.attachment = attachment.eval().requires_grad_(False)
        self.device = device
        self.hooked_feature: torch.Tensor | None = None
        self.hook_handle: Any = None
        self.register_hook()

    def register_hook(self) -> None:
        if self.hook_handle is not None:
            return
        layer = self.model.depth_head.scratch.output_conv2[2]
        self.hook_handle = layer.register_forward_pre_hook(self._capture)

    def remove_hook(self) -> None:
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None

    def _capture(
        self, _module: nn.Module, inputs: tuple[torch.Tensor, ...]
    ) -> None:
        self.hooked_feature = inputs[0].detach()

    @torch.inference_mode()
    def official_forward(
        self, images: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        self.hooked_feature = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            predictions = self.model(images.to(self.device))
        if self.hooked_feature is None:
            raise RuntimeError("VGGT depth hook did not run")
        frames = images.shape[0]
        native = self.hooked_feature.unflatten(0, (1, frames))[0].float()
        return predictions, native

    @torch.inference_mode()
    def canonical_feature(self, images: torch.Tensor) -> torch.Tensor:
        _, native = self.official_forward(images)
        with torch.autocast("cuda", enabled=False):
            resized = F.interpolate(
                native,
                CANONICAL_SIZE,
                mode="bilinear",
                align_corners=False,
            )
            feature = self.attachment(resized)
        if feature.shape != (images.shape[0], 32, 64, 80):
            raise RuntimeError(
                f"Unexpected canonical VGGT shape: {tuple(feature.shape)}"
            )
        return feature.detach()


def load_official_images(
    paths: list[Path], source_root: Path
) -> torch.Tensor:
    source_path = str(source_root.resolve())
    if source_path not in sys.path:
        sys.path.insert(0, source_path)
    from vggt.utils.load_fn import load_and_preprocess_images

    return load_and_preprocess_images([str(path) for path in paths], mode="crop")


def tensor_preprocess_analog(path: Path) -> torch.Tensor:
    image = np.asarray(Image.open(path).convert("RGB"))
    tensor = (
        torch.from_numpy(np.array(image, copy=True))
        .permute(2, 0, 1)
        .float()
        .div(255)
    )
    height, width = tensor.shape[-2:]
    new_width = 518
    new_height = round(height * new_width / width / 14) * 14
    tensor = F.interpolate(
        tensor[None],
        (new_height, new_width),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )[0]
    if new_height > 518:
        start = (new_height - 518) // 2
        tensor = tensor[:, start : start + 518]
    return tensor


def source_hashes(vggt_root: Path) -> dict[str, str]:
    files = {
        "probe": Path(__file__).resolve(),
        "vggt_model": vggt_root / "vggt/models/vggt.py",
        "vggt_aggregator": vggt_root / "vggt/models/aggregator.py",
        "vggt_dpt": vggt_root / "vggt/heads/dpt_head.py",
        "vggt_preprocess": vggt_root / "vggt/utils/load_fn.py",
    }
    return {name: sha256_file(path) for name, path in files.items()}


def frozen_manifest(
    args: argparse.Namespace,
    selected_sequences: list[str],
) -> dict[str, Any]:
    frame_lists = {}
    for name in selected_sequences:
        paths = sequence_paths(name)
        frame_lists[name] = [
            [str(path) for path in group] for group in paths
        ]
    return {
        "mode": args.mode,
        "sequence": args.sequence,
        "device": args.device,
        "protocol": {
            "sequences": selected_sequences,
            "max_frames": MAX_FRAMES,
            "window_size": WINDOW_SIZE,
            "canonical_size": list(CANONICAL_SIZE),
            "feature_size": list(FEATURE_SIZE),
            "offsets_input_px": list(OFFSETS),
            "epsilon": EPSILON,
            "scored_preprocess": "official PIL crop only",
            "vggt_autocast": "cuda bfloat16",
            "all_post_hook_computation": "float32",
            "allow_tf32_matmul": True,
            "allow_tf32_cudnn": True,
            "data_scope": "training only; d8/d9 prohibited",
        },
        "artifacts": {
            "vggt_root": str(args.vggt_root.resolve()),
            "vggt_commit": "a288dd0f14786c93483e45524328726ab7b1b4ce",
            "vggt_checkpoint": str(args.vggt_checkpoint.resolve()),
            "vggt_checkpoint_bytes": args.vggt_checkpoint.stat().st_size,
            "vggt_checkpoint_sha256": EXPECTED_VGGT_SHA256,
            "sav_checkpoint": str(args.sav_checkpoint.resolve()),
            "sav_checkpoint_sha256": EXPECTED_SAV_SHA256,
            "source_sha256": source_hashes(args.vggt_root),
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device_name": (
                torch.cuda.get_device_name(torch.device(args.device))
                if torch.cuda.is_available()
                else None
            ),
        },
        "frame_lists": frame_lists,
        "frame_lists_sha256": sha256_json(frame_lists),
    }


def verify_checkpoint_hashes(args: argparse.Namespace) -> dict[str, bool]:
    return {
        "vggt": sha256_file(args.vggt_checkpoint)
        == EXPECTED_VGGT_SHA256,
        "sav": sha256_file(args.sav_checkpoint) == EXPECTED_SAV_SHA256,
    }


def summarize_windows(
    branch_features: dict[str, tuple[torch.Tensor, torch.Tensor]],
    disparity: torch.Tensor,
    valid: torch.Tensor,
) -> dict[str, Any]:
    device = next(iter(branch_features.values()))[0].device
    grid, mask = scorer_geometry(disparity, valid, device)
    result: dict[str, Any] = {}
    metric_keys = ("top1_pct", "top2_pct", "pairwise_pct", "margin")
    for branch, (left, right) in branch_features.items():
        windows = []
        for start in range(0, MAX_FRAMES, WINDOW_SIZE):
            end = start + WINDOW_SIZE
            row = score_candidates(
                left[start:end],
                right[start:end],
                grid[start:end],
                mask[start:end],
            )
            row["start_frame"] = start
            row["end_frame_exclusive"] = end
            windows.append(row)
        result[branch] = {
            "windows": windows,
            "sequence_mean": {
                key: float(np.mean([row[key] for row in windows]))
                for key in metric_keys
            },
            "pixels": int(sum(row["pixels"] for row in windows)),
        }
    return result


@torch.inference_mode()
def extract_vggt_branches(
    extractor: FullVGGTExtractor,
    left_paths: list[Path],
    right_paths: list[Path],
    source_root: Path,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    full_views = []
    singleton_views = []
    for paths in (left_paths, right_paths):
        full = []
        for start in range(0, MAX_FRAMES, WINDOW_SIZE):
            images = load_official_images(
                paths[start : start + WINDOW_SIZE], source_root
            )
            full.append(extractor.canonical_feature(images))
        full_views.append(torch.cat(full))

        singleton = []
        for path in paths:
            images = load_official_images([path], source_root)
            singleton.append(extractor.canonical_feature(images))
        singleton_views.append(torch.cat(singleton))
    return {
        "vggt_full": (full_views[0], full_views[1]),
        "vggt_singleton": (singleton_views[0], singleton_views[1]),
    }


def run_audit(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    device = torch.device(args.device)
    left_paths, right_paths, _ = sequence_paths("d1_k1")
    checkpoint_hashes = verify_checkpoint_hashes(args)
    depthnet = load_sav_depthnet(args.sav_checkpoint, device)
    extractor = FullVGGTExtractor(
        args.vggt_root,
        args.vggt_checkpoint,
        depthnet.conv,
        device,
    )

    official = load_official_images([left_paths[0]], args.vggt_root)
    analog = tensor_preprocess_analog(left_paths[0])
    preprocess_error = (official[0] - analog).abs()

    extractor.remove_hook()
    with torch.inference_mode(), torch.autocast(
        "cuda", dtype=torch.bfloat16
    ):
        depth_without_hook = extractor.model(official.to(device))["depth"]
    extractor.register_hook()
    depth_with_hook, native = extractor.official_forward(official)
    depth_with_hook = depth_with_hook["depth"]
    hook_depth_max_abs = float(
        (depth_without_hook - depth_with_hook).abs().max()
    )

    canonical = extractor.canonical_feature(official)
    with torch.autocast("cuda", enabled=False):
        direct_canonical = depthnet.conv(
            F.interpolate(
                native.float(),
                CANONICAL_SIZE,
                mode="bilinear",
                align_corners=False,
            )
        )
    wrapper_max_abs = float((canonical - direct_canonical).abs().max())
    repeat = extractor.canonical_feature(official)
    repeat_max_abs = float((canonical - repeat).abs().max())

    right = load_official_images([right_paths[0]], args.vggt_root)
    right_before = extractor.canonical_feature(right)
    extractor.canonical_feature(official)
    right_after = extractor.canonical_feature(right)
    state_leak_max_abs = float((right_before - right_after).abs().max())

    five = load_official_images(left_paths[:WINDOW_SIZE], args.vggt_root)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    five_feature = extractor.canonical_feature(five)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    peak_bytes = torch.cuda.max_memory_allocated(device)

    feature_contract = (
        five_feature.shape == (WINDOW_SIZE, 32, 64, 80)
        and not five_feature.requires_grad
        and bool(torch.isfinite(five_feature).all())
        and float(five_feature.std()) > 0
    )
    checks = {
        "checkpoint_hashes": all(checkpoint_hashes.values()),
        "strict_loads": True,
        "hook_depth_unchanged_exact": hook_depth_max_abs == 0.0,
        "wrapper_direct_exact": wrapper_max_abs == 0.0,
        "singleton_repeat_exact": repeat_max_abs == 0.0,
        "feature_contract": feature_contract,
        "preprocess_diagnostic_recorded": True,
        "no_cross_call_state_leak_exact": state_leak_max_abs == 0.0,
        "t5_fits_a100_40gb": peak_bytes < 40 * 1024**3,
    }
    output = {
        "manifest_sha256": sha256_json(manifest),
        "checks": checks,
        "passed": all(checks.values()),
        "measurements": {
            "checkpoint_hashes": checkpoint_hashes,
            "hook_depth_max_abs": hook_depth_max_abs,
            "wrapper_direct_max_abs": wrapper_max_abs,
            "singleton_repeat_max_abs": repeat_max_abs,
            "state_leak_max_abs": state_leak_max_abs,
            "feature_shape": list(five_feature.shape),
            "feature_dtype": str(five_feature.dtype),
            "feature_std": float(five_feature.std()),
            "official_shape": list(official.shape),
            "preprocess_mean_abs": float(preprocess_error.mean()),
            "preprocess_max_abs": float(preprocess_error.max()),
            "preprocess_mean_threshold": 1 / 255,
            "preprocess_max_threshold": 3 / 255,
            "preprocess_within_diagnostic_threshold": bool(
                preprocess_error.mean() <= 1 / 255
                and preprocess_error.max() <= 3 / 255
            ),
            "t5_elapsed_seconds": elapsed,
            "t5_peak_allocated_bytes": peak_bytes,
        },
    }
    write_json(args.output_dir / "prelaunch_audit.json", output)
    if not output["passed"]:
        raise RuntimeError("Structural prelaunch audit failed")
    print(json.dumps(output, indent=2, sort_keys=True))


def run_score(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    audit_path = args.output_dir / "prelaunch_audit.json"
    audit = json.loads(audit_path.read_text())
    if not audit["passed"]:
        raise RuntimeError("Frozen screen is prohibited: prelaunch did not pass")
    device = torch.device(args.device)
    images, disparity, valid = load_canonical_sequence(args.sequence)
    left_paths, right_paths, _ = sequence_paths(args.sequence)
    depthnet = load_sav_depthnet(args.sav_checkpoint, device)
    vda = extract_vda(depthnet, images, device)
    extractor = FullVGGTExtractor(
        args.vggt_root,
        args.vggt_checkpoint,
        depthnet.conv,
        device,
    )
    branches = {"vda": vda}
    branches.update(
        extract_vggt_branches(
            extractor, left_paths, right_paths, args.vggt_root
        )
    )
    result = {
        "manifest_sha256": sha256_json(manifest),
        "sequence": args.sequence,
        "branches": summarize_windows(branches, disparity, valid),
    }
    output_path = args.output_dir / f"{args.sequence}.json"
    write_json(output_path, result)
    print(json.dumps(result, indent=2, sort_keys=True))


def run_aggregate(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    sequence_results = {
        name: json.loads((args.output_dir / f"{name}.json").read_text())
        for name in SEQUENCES
    }
    branches = ("vda", "vggt_full", "vggt_singleton")
    metrics = ("top1_pct", "top2_pct", "pairwise_pct", "margin")
    macro = {
        branch: {
            metric: float(
                np.mean(
                    [
                        sequence_results[name]["branches"][branch][
                            "sequence_mean"
                        ][metric]
                        for name in SEQUENCES
                    ]
                )
            )
            for metric in metrics
        }
        for branch in branches
    }
    sequence_deltas = {}
    for name in SEQUENCES:
        full = sequence_results[name]["branches"]["vggt_full"][
            "sequence_mean"
        ]
        vda = sequence_results[name]["branches"]["vda"]["sequence_mean"]
        sequence_deltas[name] = {
            "top1_vs_vda": full["top1_pct"] - vda["top1_pct"],
            "pairwise_vs_vda": full["pairwise_pct"] - vda["pairwise_pct"],
        }
    positive_sequences = sum(
        row["top1_vs_vda"] > 0 and row["pairwise_vs_vda"] > 0
        for row in sequence_deltas.values()
    )
    gates = {
        "macro_top1_vs_vda_ge_5pp": (
            macro["vggt_full"]["top1_pct"] - macro["vda"]["top1_pct"]
            >= 5.0
        ),
        "macro_pairwise_vs_vda_ge_3pp": (
            macro["vggt_full"]["pairwise_pct"]
            - macro["vda"]["pairwise_pct"]
            >= 3.0
        ),
        "both_positive_on_at_least_two_sequences": positive_sequences >= 2,
        "full_exceeds_singleton_both_macro_metrics": (
            macro["vggt_full"]["top1_pct"]
            > macro["vggt_singleton"]["top1_pct"]
            and macro["vggt_full"]["pairwise_pct"]
            > macro["vggt_singleton"]["pairwise_pct"]
        ),
    }
    result = {
        "manifest_sha256": sha256_json(manifest),
        "macro": macro,
        "sequence_deltas": sequence_deltas,
        "gates": gates,
        "passed": all(gates.values()),
        "scope": (
            "A failure closes only fixed-checkpoint official-preprocess "
            "current-tap separate-view no-projector direct VGGT transplant."
        ),
    }
    write_json(args.output_dir / "frozen_screen_summary.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    selected = [args.sequence] if args.sequence else list(SEQUENCES)
    manifest = frozen_manifest(args, selected)
    manifest_path = args.output_dir / (
        f"manifest_{args.mode}_{args.sequence or 'all'}.json"
    )
    write_json(manifest_path, manifest)

    if args.mode == "audit":
        run_audit(args, manifest)
    elif args.mode == "score":
        run_score(args, manifest)
    else:
        run_aggregate(args, manifest)


if __name__ == "__main__":
    main()

