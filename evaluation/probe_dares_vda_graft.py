"""Frozen DARES task-vector graft screen for StereoAnyVideo."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from stereoanyvideo.models.core.dares_graft import (
    DIM,
    GROUP_CYCLE_ASSIGNMENT,
    IDENTITY_ASSIGNMENT,
    LAYERS,
    apply_dares_graft,
    base_qkv,
    base_mapping_records,
    lora_delta,
    lora_keys,
    parameter_buffer_hashes,
    target_qkv_name,
    tensor_sha256,
    token_equivalence_error,
    validate_dares_inventory,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECTS_ROOT = REPO_ROOT.parent
DARES_ROOT = PROJECTS_ROOT / "DARES"
DARES_CHECKPOINT = DARES_ROOT / "best_weights/best_weights/depth_model.pth"
SAV_CHECKPOINT = REPO_ROOT / "checkpoints/StereoAnyVideo_MIX.pth"
VDA_CHECKPOINT = (
    REPO_ROOT
    / "models/Video-Depth-Anything/checkpoints/video_depth_anything_vits.pth"
)
SCARED_PROCESSED = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared_processed"
)
SCARED_RAW = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared"
)
SPLIT_ROOT = DARES_ROOT / "splits/endovis"
EXPECTED_REPO_COMMIT = "176f064d37fcacc1af348442328e8491b87f580e"
EXPECTED_DARES_COMMIT = "51dbeb4dda09f86f409d9e3c8865d8c3a6c13d6d"
EXPECTED_HASHES = {
    "sav_checkpoint": (
        "04a56e5ccc9694429ae1c5f26ff3e926c8e4fb475d06efeb36a10d651422da6a"
    ),
    "vda_checkpoint": (
        "13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609"
    ),
    "dares_checkpoint": (
        "7cc3e4f01198f078457582dc7847668bf98c0f52f50d6fd794227c6989175dd4"
    ),
    "train_split": (
        "1c3b5fe3558ac8502dbc8916ee61f7d81441f2a989c3973d681c115eb1a66055"
    ),
    "val_split": (
        "5b9bb701556d874fbf62a5a27c76527356e53897bdc8587050fa8c0b912db5e0"
    ),
    "test_split": (
        "ac74f330b6d02077e6a8ca224d28b1394083efd9ea2111b2148630033bc93f76"
    ),
}
SEQUENCES = {
    "d2_k3": ("dataset2/keyframe3", 2, 3),
    "d3_k3": ("dataset3/keyframe3", 3, 3),
    "d4_k3": ("dataset4/keyframe3", 4, 3),
    "d5_k3": ("dataset5/keyframe3", 5, 3),
    "d6_k3": ("dataset6/keyframe3", 6, 3),
    "d7_k3": ("dataset7/keyframe3", 7, 3),
}
RAW_FRAME_IDS = tuple(range(2, 22))
BRANCHES = (
    "sav_native",
    "zero_graft",
    "dares_graft",
    "group_cycle_control",
)
IMAGE_SIZE = (256, 320)
WINDOW_SIZE = 5
SAV_ITERS = 12
DISPARITY_SCALE = 128.0
TOKEN_TOLERANCE = 2e-6
ZERO_OUTPUT_TOLERANCE = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("audit", "score", "aggregate"), required=True
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--sequence", choices=tuple(SEQUENCES))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--protocol_sha256")
    parser.add_argument("--prelaunch_sha256")
    args = parser.parse_args()
    if args.mode == "score" and args.sequence is None:
        parser.error("--sequence is required in score mode")
    if args.mode != "audit":
        if not args.protocol_sha256 or not args.prelaunch_sha256:
            parser.error(
                "score/aggregate require --protocol_sha256 and "
                "--prelaunch_sha256"
            )
    return args


def sha256_file(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def with_self_hash(value: dict[str, Any]) -> dict[str, Any]:
    if "canonical_sha256" in value:
        raise ValueError("canonical_sha256 must be absent before hashing")
    output = copy.deepcopy(value)
    output["canonical_sha256"] = canonical_sha256(value)
    return output


def verify_self_hash(value: dict[str, Any]) -> str:
    expected = value.get("canonical_sha256")
    if not isinstance(expected, str):
        raise RuntimeError("Artifact has no canonical self-hash")
    payload = dict(value)
    del payload["canonical_sha256"]
    actual = canonical_sha256(payload)
    if actual != expected:
        raise RuntimeError(
            f"Artifact self-hash mismatch: {actual} != {expected}"
        )
    return actual


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def git_value(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ("git", "-C", str(root), *args), text=True
    ).strip()


def parse_split(path: Path) -> list[tuple[str, int, str]]:
    rows = []
    for index, line in enumerate(path.read_text().splitlines(), start=1):
        fields = line.split()
        if len(fields) != 3:
            raise RuntimeError(f"Invalid split row {path}:{index}: {line}")
        rows.append((fields[0], int(fields[1]), fields[2]))
    return rows


def selected_paths(
    name: str, *, include_hashes: bool = True
) -> list[dict[str, Any]]:
    folder, dataset_id, keyframe_id = SEQUENCES[name]
    data = (
        SCARED_PROCESSED
        / f"dataset_{dataset_id}"
        / f"keyframe_{keyframe_id}"
        / "data"
    )
    rows = []
    for raw_id in RAW_FRAME_IDS:
        processed_id = raw_id - 1
        filename = f"{processed_id:06d}.png"
        raw = (
            SCARED_RAW
            / f"dataset_{dataset_id}"
            / f"keyframe_{keyframe_id}"
            / "Image_L"
            / f"{raw_id:010d}.png"
        )
        left = data / "left_rectified" / filename
        right = data / "right_rectified" / filename
        disparity = data / "disparity" / filename
        paths = (raw, left, right, disparity)
        if not all(path.is_file() for path in paths):
            missing = [str(path) for path in paths if not path.is_file()]
            raise RuntimeError(f"Missing selected files: {missing}")
        rows.append(
            {
                "official_row": [folder, raw_id, "l"],
                "raw_left": str(raw.resolve()),
                "processed_index": processed_id,
                "left": str(left.resolve()),
                "right": str(right.resolve()),
                "gt": str(disparity.resolve()),
            }
        )
    if include_hashes:
        jobs = [
            (index, field, Path(row[field]))
            for index, row in enumerate(rows)
            for field in ("left", "right", "gt")
        ]
        with ThreadPoolExecutor(max_workers=12) as executor:
            hashes = list(
                executor.map(lambda job: sha256_file(job[2]), jobs)
            )
        for (index, field, _), digest in zip(jobs, hashes, strict=True):
            rows[index][f"{field}_sha256"] = digest
    return rows


def frame_manifest() -> dict[str, list[dict[str, Any]]]:
    train_rows = parse_split(SPLIT_ROOT / "train_files.txt")
    val_rows = set(parse_split(SPLIT_ROOT / "val_files.txt"))
    train_folders = {row[0] for row in train_rows}
    output = {}
    for name, (folder, _, _) in SEQUENCES.items():
        if folder in train_folders:
            raise RuntimeError(f"Selected folder occurs in DARES train: {folder}")
        rows = selected_paths(name, include_hashes=True)
        for row in rows:
            if tuple(row["official_row"]) not in val_rows:
                raise RuntimeError(
                    f"Selected row is absent from DARES val: "
                    f"{row['official_row']}"
                )
        output[name] = rows
    return output


def source_hashes() -> dict[str, str]:
    files = {
        "probe": Path(__file__).resolve(),
        "graft": REPO_ROOT / "models/core/dares_graft.py",
        "sav_core": REPO_ROOT / "models/core/stereoanyvideo.py",
        "extractor": REPO_ROOT / "models/core/extractor.py",
        "corr": REPO_ROOT / "models/core/corr.py",
        "vda": (
            REPO_ROOT
            / "models/Video-Depth-Anything/video_depth_anything/video_depth.py"
        ),
        "vda_dino": (
            REPO_ROOT
            / "models/Video-Depth-Anything/video_depth_anything/dinov2.py"
        ),
        "vda_head": (
            REPO_ROOT
            / "models/Video-Depth-Anything/video_depth_anything/dpt_temporal.py"
        ),
    }
    return {name: sha256_file(path) for name, path in files.items()}


def current_sources() -> dict[str, Any]:
    actual_hashes = {
        "sav_checkpoint": sha256_file(SAV_CHECKPOINT),
        "vda_checkpoint": sha256_file(VDA_CHECKPOINT),
        "dares_checkpoint": sha256_file(DARES_CHECKPOINT),
        "train_split": sha256_file(SPLIT_ROOT / "train_files.txt"),
        "val_split": sha256_file(SPLIT_ROOT / "val_files.txt"),
        "test_split": sha256_file(SPLIT_ROOT / "test_files.txt"),
    }
    if actual_hashes != EXPECTED_HASHES:
        raise RuntimeError(
            f"Immutable source hash mismatch: {actual_hashes}"
        )
    commits = {
        "stereoanyvideo": git_value(REPO_ROOT, "rev-parse", "HEAD"),
        "dares": git_value(DARES_ROOT, "rev-parse", "HEAD"),
    }
    expected_commits = {
        "stereoanyvideo": EXPECTED_REPO_COMMIT,
        "dares": EXPECTED_DARES_COMMIT,
    }
    if commits != expected_commits:
        raise RuntimeError(f"Repository commit mismatch: {commits}")
    return {
        "commits": commits,
        "immutable_sha256": actual_hashes,
        "source_sha256": source_hashes(),
    }


def build_protocol() -> dict[str, Any]:
    sources = current_sources()
    frames = frame_manifest()
    return {
        "name": "DARES-to-VDA exact LoRA graft frozen screen",
        "version": 1,
        "sources": sources,
        "cohort": {
            "sequences": list(SEQUENCES),
            "official_raw_frame_ids": list(RAW_FRAME_IDS),
            "processed_index_rule": "processed_index = raw_frame_id - 1",
            "frames": frames,
            "scope": (
                "balanced prefix of all six DARES validation folders; "
                "train-folder-disjoint; not external generalization"
            ),
        },
        "branches": {
            "names": list(BRANCHES),
            "correct_assignment": list(IDENTITY_ASSIGNMENT),
            "group_cycle_assignment": list(GROUP_CYCLE_ASSIGNMENT),
            "assignment_direction": "target_l <- source_assignment[l]",
            "scale": {
                "sav_native": None,
                "zero_graft": 0,
                "dares_graft": 1,
                "group_cycle_control": 1,
            },
        },
        "inference": {
            "image_size": list(IMAGE_SIZE),
            "window_size": WINDOW_SIZE,
            "nonoverlap_windows_per_sequence": 4,
            "sav_iters": SAV_ITERS,
            "precision": "FP32; autocast disabled",
            "output": "abs(released signed disparity)",
        },
        "gt": {
            "decode": "native uint16 / 128",
            "resize": (
                "masked bilinear to 256x320 align_corners=False; "
                "multiply by 320/native_width"
            ),
            "valid": (
                "support>0.999 and GT>0; nonfinite prediction on valid fails"
            ),
        },
        "metrics": {
            "epe": "mean absolute disparity error",
            "bad1_bad2_bad3": "percentage absolute error > 1/2/3 px",
            "bias": "mean signed disparity error",
            "median_abs_error": "median absolute disparity error",
            "tce": (
                "mean absolute predicted-vs-GT disparity change; "
                "adjacent pairs only within each T=5 window"
            ),
            "aggregation": (
                "equal frames within window; equal windows within sequence; "
                "equal sequences within macro"
            ),
        },
        "gates": {
            "macro_epe": "dares <= 0.95 * native",
            "macro_bad2_tce": (
                "dares bad2 < native bad2 and dares TCE <= 1.02*native"
            ),
            "per_sequence_native": (
                "at least 4/6 dares EPE <= 0.98*native"
            ),
            "per_sequence_tce": "all 6 dares TCE <= 1.05*native",
            "macro_specificity": "dares EPE <= 0.97*group_cycle",
            "per_sequence_specificity": (
                "at least 4/6 dares EPE <= 0.98*group_cycle"
            ),
        },
        "forbidden": [
            "test-folder confirmation",
            "training",
            "multiplier/layer/QV search",
            "additional controls",
            "d8/d9 access",
            "post-failure rescue",
        ],
    }


def write_protocol(output_dir: Path, protocol: dict[str, Any]) -> str:
    artifact = with_self_hash(protocol)
    write_json(output_dir / "protocol_manifest.json", artifact)
    return artifact["canonical_sha256"]


def verify_protocol(
    output_dir: Path,
    expected_protocol_sha256: str,
    sequence: str | None = None,
) -> dict[str, Any]:
    path = output_dir / "protocol_manifest.json"
    artifact = json.loads(path.read_text())
    actual = verify_self_hash(artifact)
    if actual != expected_protocol_sha256:
        raise RuntimeError("Protocol hash differs from CLI expectation")
    payload = dict(artifact)
    del payload["canonical_sha256"]
    if payload.get("sources") != current_sources():
        raise RuntimeError("Current immutable/source hashes differ")
    if sequence is not None:
        current_frames = selected_paths(sequence, include_hashes=True)
        expected_frames = payload["cohort"]["frames"][sequence]
        if current_frames != expected_frames:
            raise RuntimeError(f"{sequence} frame/GT manifest changed")
    return artifact


def verify_prelaunch(
    output_dir: Path,
    expected_protocol_sha256: str,
    expected_prelaunch_sha256: str,
    sequence: str | None = None,
) -> dict[str, Any]:
    verify_protocol(output_dir, expected_protocol_sha256, sequence)
    path = output_dir / "prelaunch_audit.json"
    audit = json.loads(path.read_text())
    actual = verify_self_hash(audit)
    if actual != expected_prelaunch_sha256:
        raise RuntimeError("Prelaunch hash differs from CLI expectation")
    if audit.get("protocol_sha256") != expected_protocol_sha256:
        raise RuntimeError("Prelaunch parent protocol mismatch")
    if not audit.get("passed"):
        raise RuntimeError("Prelaunch did not pass")
    return audit


def load_dares_state() -> dict[str, torch.Tensor]:
    state = torch.load(
        DARES_CHECKPOINT, map_location="cpu", weights_only=True
    )
    if not isinstance(state, dict):
        raise RuntimeError("DARES checkpoint is not a tensor mapping")
    validate_dares_inventory(state)
    return state


def load_sav_cpu() -> torch.nn.Module:
    from stereoanyvideo.models.core.stereoanyvideo import StereoAnyVideo

    model = StereoAnyVideo(mixed_precision=False)
    state = torch.load(
        SAV_CHECKPOINT, map_location="cpu", weights_only=False
    )
    state = state.get("model", state)
    state = state.get("state_dict", state)
    if next(iter(state)).startswith("module."):
        state = {
            key.removeprefix("module."): value for key, value in state.items()
        }
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"SAV strict load failed: {incompatible}")
    return model.eval().requires_grad_(False)


def configure_branch(
    model: torch.nn.Module,
    state: dict[str, torch.Tensor],
    branch: str,
) -> list[dict[str, Any]]:
    if branch == "sav_native":
        return []
    if branch == "zero_graft":
        return apply_dares_graft(
            model, state, IDENTITY_ASSIGNMENT, scale=0.0
        )
    if branch == "dares_graft":
        return apply_dares_graft(
            model, state, IDENTITY_ASSIGNMENT, scale=1.0
        )
    if branch == "group_cycle_control":
        return apply_dares_graft(
            model, state, GROUP_CYCLE_ASSIGNMENT, scale=1.0
        )
    raise ValueError(f"Unknown branch: {branch}")


def load_sequence(name: str) -> tuple[torch.Tensor, torch.Tensor]:
    rows = selected_paths(name, include_hashes=False)
    frames = []
    disparities = []
    for row in rows:
        pair = []
        for field in ("left", "right"):
            image = cv2.imread(row[field], cv2.IMREAD_COLOR)
            if image is None:
                raise OSError(row[field])
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pair.append(
                torch.from_numpy(np.ascontiguousarray(image))
                .permute(2, 0, 1)
                .float()
            )
        frames.append(torch.stack(pair))
        raw = cv2.imread(row["gt"], cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise OSError(row["gt"])
        disparities.append(
            torch.from_numpy(raw.astype(np.float32) / DISPARITY_SCALE)
        )

    images = F.interpolate(
        torch.stack(frames).flatten(0, 1),
        IMAGE_SIZE,
        mode="bilinear",
        align_corners=False,
    ).unflatten(0, (len(rows), 2))
    disparity = torch.stack(disparities)[:, None]
    native_width = disparity.shape[-1]
    native_valid = disparity > 0
    support = F.interpolate(
        native_valid.float(),
        IMAGE_SIZE,
        mode="bilinear",
        align_corners=False,
    )
    target = F.interpolate(
        disparity * native_valid,
        IMAGE_SIZE,
        mode="bilinear",
        align_corners=False,
    )
    target /= support.clamp_min(1e-6)
    target *= IMAGE_SIZE[1] / native_width
    target[support <= 0.999] = 0
    return images, target


@torch.inference_mode()
def predict_window(
    model: torch.nn.Module,
    window: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    started = time.perf_counter()
    with torch.autocast("cuda", enabled=False):
        signed = model(
            window[:, 0][None].to(device),
            window[:, 1][None].to(device),
            iters=SAV_ITERS,
            test_mode=True,
        )[:, 0]
    torch.cuda.synchronize(device)
    return signed.abs().float(), time.perf_counter() - started


def tensor_summary(value: torch.Tensor) -> dict[str, Any]:
    value = value.detach()
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "finite": bool(torch.isfinite(value).all()),
        "rms": float(value.float().square().mean().sqrt()),
    }


def predict_with_taps(
    model: torch.nn.Module,
    window: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, float, dict[str, list[dict[str, Any]]]]:
    diagnostics: dict[str, list[dict[str, Any]]] = {
        f"block_{layer}": [] for layer in (2, 5, 8, 11)
    }
    diagnostics["temporal_head"] = []
    handles = []
    backbone = model.depthnet.depthanything
    for layer in (2, 5, 8, 11):
        handles.append(
            backbone.pretrained.blocks[layer].register_forward_hook(
                lambda _module, _inputs, output, key=f"block_{layer}": (
                    diagnostics[key].append(tensor_summary(output))
                )
            )
        )
    handles.append(
        backbone.head.register_forward_hook(
            lambda _module, _inputs, output: diagnostics[
                "temporal_head"
            ].append(tensor_summary(output))
        )
    )
    try:
        prediction, elapsed = predict_window(model, window, device)
    finally:
        for handle in handles:
            handle.remove()
    if not all(
        item["finite"]
        for values in diagnostics.values()
        for item in values
    ):
        raise RuntimeError("Nonfinite VDA tap diagnostic")
    return prediction, elapsed, diagnostics


def changed_model_tensors(
    before: dict[str, str], after: dict[str, str]
) -> list[str]:
    if before.keys() != after.keys():
        raise RuntimeError("Model parameter/buffer inventory changed")
    return sorted(name for name in before if before[name] != after[name])


def audit_parameter_change(
    state: dict[str, torch.Tensor], branch: str
) -> dict[str, Any]:
    model = load_sav_cpu()
    base_records = base_mapping_records(
        model.depthnet.depthanything.pretrained, state
    )
    before = parameter_buffer_hashes(model)
    records = configure_branch(model, state, branch)
    after = parameter_buffer_hashes(model)
    changed = changed_model_tensors(before, after)
    expected = (
        []
        if branch in ("sav_native", "zero_graft")
        else [f"parameter:{target_qkv_name(layer)}" for layer in range(LAYERS)]
    )
    if changed != sorted(expected):
        raise RuntimeError(f"Unexpected {branch} tensor changes: {changed}")
    for layer in range(LAYERS):
        qkv = model.depthnet.depthanything.pretrained.blocks[
            layer
        ].attn.qkv
        base_weight, base_bias = base_qkv(state, layer)
        if not torch.equal(
            qkv.weight[DIM : 2 * DIM].cpu(),
            base_weight[DIM : 2 * DIM],
        ):
            raise RuntimeError(f"{branch} changed K at layer {layer}")
        if not torch.equal(qkv.bias.cpu(), base_bias):
            raise RuntimeError(f"{branch} changed QKV bias at layer {layer}")
    if branch != "sav_native":
        try:
            configure_branch(model, state, branch)
        except RuntimeError as error:
            double_graft_rejected = "only be applied once" in str(error)
        else:
            double_graft_rejected = False
        if not double_graft_rejected:
            raise RuntimeError("Double graft was not rejected")
    else:
        double_graft_rejected = True
    return {
        "base_mapping_records": base_records,
        "before_sha256": before,
        "after_sha256": after,
        "changed": changed,
        "merge_records": records,
        "double_graft_rejected": double_graft_rejected,
    }


def lora_records(state: dict[str, torch.Tensor]) -> list[dict[str, Any]]:
    records = []
    seen = set()
    for layer in range(LAYERS):
        for projection in ("query", "value"):
            key_a, key_b = lora_keys(layer, projection)
            for key in (key_a, key_b):
                if key in seen:
                    raise RuntimeError(f"Duplicate LoRA key: {key}")
                seen.add(key)
            value_a, value_b = state[key_a], state[key_b]
            delta = lora_delta(state, layer, projection)
            records.append(
                {
                    "layer": layer,
                    "projection": projection,
                    "a": {
                        "key": key_a,
                        "shape": list(value_a.shape),
                        "dtype": str(value_a.dtype),
                        "sha256": tensor_sha256(value_a),
                    },
                    "b": {
                        "key": key_b,
                        "shape": list(value_b.shape),
                        "dtype": str(value_b.dtype),
                        "sha256": tensor_sha256(value_b),
                    },
                    "rank": value_a.shape[0],
                    "delta_fro": float(delta.norm()),
                    "delta_max_abs": float(delta.abs().max()),
                    "delta_sha256": tensor_sha256(delta),
                }
            )
    if len(records) != 24 or len(seen) != 48:
        raise RuntimeError("DARES LoRA inventory is not one-to-one")
    return records


def run_audit(args: argparse.Namespace) -> None:
    protocol = build_protocol()
    protocol_sha = write_protocol(args.output_dir, protocol)
    state = load_dares_state()
    lora = lora_records(state)
    tokens = torch.linspace(-1.0, 1.0, 2 * 7 * DIM).reshape(2, 7, DIM)
    token_errors = {
        f"{layer}_{projection}": token_equivalence_error(
            state, layer, projection, tokens
        )
        for layer in range(LAYERS)
        for projection in ("query", "value")
    }
    if max(token_errors.values()) > TOKEN_TOLERANCE:
        raise RuntimeError(f"Token equivalence failed: {token_errors}")

    parameter_audits = {
        branch: audit_parameter_change(state, branch)
        for branch in BRANCHES
    }
    base_records = parameter_audits["sav_native"]["base_mapping_records"]
    for value in parameter_audits.values():
        del value["base_mapping_records"]

    device = torch.device(args.device)
    images, target = load_sequence("d2_k3")
    window = images[:WINDOW_SIZE]
    valid = target[:WINDOW_SIZE].to(device) > 0
    predictions = {}
    tap_diagnostics = {}
    branch_times = {}
    branch_peak_bytes = {}
    for branch in BRANCHES:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model = load_sav_cpu()
        configure_branch(model, state, branch)
        model = model.to(device)
        prediction, elapsed, taps = predict_with_taps(
            model, window, device
        )
        predictions[branch] = prediction.cpu()
        tap_diagnostics[branch] = taps
        branch_times[branch] = elapsed
        branch_peak_bytes[branch] = torch.cuda.max_memory_allocated(device)
        del model
        torch.cuda.empty_cache()

    native_zero_max = float(
        (
            predictions["sav_native"]
            - predictions["zero_graft"]
        ).abs().max()
    )
    reload_model = load_sav_cpu()
    configure_branch(reload_model, state, "dares_graft")
    reload_model = reload_model.to(device)
    reload_prediction, _ = predict_window(reload_model, window, device)
    reload_max = float(
        (
            reload_prediction.cpu() - predictions["dares_graft"]
        ).abs().max()
    )
    del reload_model
    torch.cuda.empty_cache()

    finite_shapes = {
        branch: {
            "shape": list(value.shape),
            "finite_on_gt": bool(
                torch.isfinite(value.to(device)[valid]).all()
            ),
        }
        for branch, value in predictions.items()
    }
    native_taps = tap_diagnostics["sav_native"]
    tap_contract = True
    for branch_taps in tap_diagnostics.values():
        if branch_taps.keys() != native_taps.keys():
            tap_contract = False
            break
        for key in native_taps:
            if len(branch_taps[key]) != len(native_taps[key]):
                tap_contract = False
                break
            for actual, expected in zip(
                branch_taps[key], native_taps[key], strict=True
            ):
                if (
                    actual["shape"] != expected["shape"]
                    or actual["dtype"] != expected["dtype"]
                    or not actual["finite"]
                ):
                    tap_contract = False
                    break
    checks = {
        "protocol_sources": True,
        "sav_strict_load": True,
        "dares_exact_inventory": True,
        "base_mapping_175_exact": (
            len(base_records) == 175
            and max(row["max_abs"] for row in base_records) == 0.0
        ),
        "lora_24_finite_nonzero": (
            len(lora) == 24
            and all(row["delta_fro"] > 0 for row in lora)
        ),
        "token_equivalence": max(token_errors.values()) <= TOKEN_TOLERANCE,
        "parameter_buffer_invariance": all(
            audit["double_graft_rejected"]
            for audit in parameter_audits.values()
        ),
        "native_zero_output_equivalence": (
            native_zero_max <= ZERO_OUTPUT_TOLERANCE
        ),
        "reload_determinism": reload_max == 0.0,
        "tap_shape_dtype_finite": tap_contract,
        "output_shape_finite": all(
            row["shape"] == [WINDOW_SIZE, 1, *IMAGE_SIZE]
            and row["finite_on_gt"]
            for row in finite_shapes.values()
        ),
        "fits_a100_40gb": max(branch_peak_bytes.values()) < 40 * 1024**3,
    }
    output = with_self_hash(
        {
            "protocol_sha256": protocol_sha,
            "passed": all(checks.values()),
            "checks": checks,
            "measurements": {
                "base_mapping_records": base_records,
                "lora_records": lora,
                "token_equivalence_max_abs": token_errors,
                "parameter_audits": parameter_audits,
                "native_zero_prediction_max_abs": native_zero_max,
                "reload_prediction_max_abs": reload_max,
                "tap_diagnostics": tap_diagnostics,
                "outputs": finite_shapes,
                "branch_seconds": branch_times,
                "branch_peak_allocated_bytes": branch_peak_bytes,
                "runtime": {
                    "python": platform.python_version(),
                    "torch": torch.__version__,
                    "cuda": torch.version.cuda,
                    "gpu": torch.cuda.get_device_name(device),
                },
                "worktree_dirty": {
                    "stereoanyvideo": bool(
                        git_value(REPO_ROOT, "status", "--short")
                    ),
                    "dares": bool(git_value(DARES_ROOT, "status", "--short")),
                },
            },
        }
    )
    write_json(args.output_dir / "prelaunch_audit.json", output)
    if not output["passed"]:
        raise RuntimeError("DARES graft prelaunch audit failed")
    print(
        json.dumps(
            {
                "protocol_sha256": protocol_sha,
                "prelaunch_sha256": output["canonical_sha256"],
                "passed": output["passed"],
                "checks": checks,
                "branch_seconds": branch_times,
                "branch_peak_allocated_bytes": branch_peak_bytes,
            },
            indent=2,
            sort_keys=True,
        )
    )


def branch_metrics(
    prediction: torch.Tensor, target: torch.Tensor
) -> dict[str, Any]:
    from stereoanyvideo.evaluation.probe_foundation_warmstart import (
        window_metrics,
    )

    return window_metrics({"branch": prediction}, target)["branch"]


def run_score(args: argparse.Namespace) -> None:
    audit = verify_prelaunch(
        args.output_dir,
        args.protocol_sha256,
        args.prelaunch_sha256,
        args.sequence,
    )
    protocol_artifact = json.loads(
        (args.output_dir / "protocol_manifest.json").read_text()
    )
    verify_self_hash(protocol_artifact)
    protocol = dict(protocol_artifact)
    del protocol["canonical_sha256"]
    expected_frames = protocol["cohort"]["frames"][args.sequence]

    images, target = load_sequence(args.sequence)
    device = torch.device(args.device)
    state = load_dares_state()
    branch_results = {}
    for branch in BRANCHES:
        model = load_sav_cpu()
        configure_branch(model, state, branch)
        model = model.to(device)
        windows = []
        for start in range(0, len(RAW_FRAME_IDS), WINDOW_SIZE):
            end = start + WINDOW_SIZE
            prediction, elapsed = predict_window(
                model, images[start:end], device
            )
            metrics = branch_metrics(
                prediction, target[start:end].to(device)
            )
            windows.append(
                {
                    "start_processed_index": RAW_FRAME_IDS[start] - 1,
                    "end_processed_index_inclusive": RAW_FRAME_IDS[end - 1] - 1,
                    "metrics": metrics,
                    "seconds": elapsed,
                }
            )
        del model
        torch.cuda.empty_cache()
        keys = (
            "epe",
            "bad1_pct",
            "bad2_pct",
            "bad3_pct",
            "bias",
            "median_abs_error",
            "tce",
        )
        branch_results[branch] = {
            "sequence_mean": {
                key: float(
                    np.mean(
                        [row["metrics"]["summary"][key] for row in windows]
                    )
                )
                for key in keys
            },
            "windows": windows,
        }

    output = with_self_hash(
        {
            "parent_prelaunch_sha256": audit["canonical_sha256"],
            "protocol_sha256": args.protocol_sha256,
            "source_sha256": protocol["sources"],
            "branch_map": protocol["branches"],
            "metric_definition": protocol["metrics"],
            "frame_manifest": expected_frames,
            "sequence": args.sequence,
            "branches": branch_results,
        }
    )
    write_json(args.output_dir / f"{args.sequence}.json", output)
    print(
        json.dumps(
            {
                "sequence": args.sequence,
                "sequence_mean": {
                    branch: value["sequence_mean"]
                    for branch, value in branch_results.items()
                },
                "canonical_sha256": output["canonical_sha256"],
            },
            indent=2,
            sort_keys=True,
        )
    )


def verify_score(
    result: dict[str, Any],
    name: str,
    protocol: dict[str, Any],
    prelaunch_sha256: str,
    protocol_sha256: str,
) -> None:
    verify_self_hash(result)
    expected = {
        "parent_prelaunch_sha256": prelaunch_sha256,
        "protocol_sha256": protocol_sha256,
        "source_sha256": protocol["sources"],
        "branch_map": protocol["branches"],
        "metric_definition": protocol["metrics"],
        "frame_manifest": protocol["cohort"]["frames"][name],
        "sequence": name,
    }
    for key, value in expected.items():
        if result.get(key) != value:
            raise RuntimeError(f"{name} score manifest mismatch: {key}")
    if set(result.get("branches", {})) != set(BRANCHES):
        raise RuntimeError(f"{name} score branch mismatch")


def run_aggregate(args: argparse.Namespace) -> None:
    prelaunch = verify_prelaunch(
        args.output_dir,
        args.protocol_sha256,
        args.prelaunch_sha256,
    )
    protocol_artifact = json.loads(
        (args.output_dir / "protocol_manifest.json").read_text()
    )
    verify_self_hash(protocol_artifact)
    protocol = dict(protocol_artifact)
    del protocol["canonical_sha256"]
    results = {}
    for name in SEQUENCES:
        result = json.loads((args.output_dir / f"{name}.json").read_text())
        verify_score(
            result,
            name,
            protocol,
            prelaunch["canonical_sha256"],
            args.protocol_sha256,
        )
        results[name] = result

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
                        results[name]["branches"][branch]["sequence_mean"][key]
                        for name in SEQUENCES
                    ]
                )
            )
            for key in metric_keys
        }
        for branch in BRANCHES
    }
    paired = {}
    for name in SEQUENCES:
        native = results[name]["branches"]["sav_native"]["sequence_mean"]
        correct = results[name]["branches"]["dares_graft"]["sequence_mean"]
        control = results[name]["branches"][
            "group_cycle_control"
        ]["sequence_mean"]
        paired[name] = {
            "correct_vs_native_epe_pct": (
                100 * (correct["epe"] / native["epe"] - 1)
            ),
            "correct_vs_control_epe_pct": (
                100 * (correct["epe"] / control["epe"] - 1)
            ),
            "native_2pct_gain": correct["epe"] <= 0.98 * native["epe"],
            "control_2pct_gain": correct["epe"] <= 0.98 * control["epe"],
            "tce_within_5pct_native": (
                correct["tce"] <= 1.05 * native["tce"]
            ),
        }
    gates = {
        "macro_epe_5pct_below_native": (
            macro["dares_graft"]["epe"]
            <= 0.95 * macro["sav_native"]["epe"]
        ),
        "macro_bad2_below_and_tce_within_2pct_native": (
            macro["dares_graft"]["bad2_pct"]
            < macro["sav_native"]["bad2_pct"]
            and macro["dares_graft"]["tce"]
            <= 1.02 * macro["sav_native"]["tce"]
        ),
        "at_least_four_sequences_2pct_below_native": (
            sum(row["native_2pct_gain"] for row in paired.values()) >= 4
        ),
        "all_sequence_tce_within_5pct_native": all(
            row["tce_within_5pct_native"] for row in paired.values()
        ),
        "macro_epe_3pct_below_group_cycle": (
            macro["dares_graft"]["epe"]
            <= 0.97 * macro["group_cycle_control"]["epe"]
        ),
        "at_least_four_sequences_2pct_below_group_cycle": (
            sum(row["control_2pct_gain"] for row in paired.values()) >= 4
        ),
    }
    output = with_self_hash(
        {
            "parent_prelaunch_sha256": prelaunch["canonical_sha256"],
            "protocol_sha256": args.protocol_sha256,
            "score_sha256": {
                name: results[name]["canonical_sha256"] for name in SEQUENCES
            },
            "macro": macro,
            "paired_sequences": paired,
            "gates": gates,
            "passed": all(gates.values()),
            "scope": (
                "Failure closes exact full-strength all-layer correctly "
                "ordered DARES Q/V graft; passing authorizes only a separate "
                "official-test confirmation protocol."
            ),
        }
    )
    write_json(args.output_dir / "frozen_screen_summary.json", output)
    print(json.dumps(output, indent=2, sort_keys=True))


def main() -> None:
    args = parse_args()
    if args.mode == "audit":
        run_audit(args)
    elif args.mode == "score":
        run_score(args)
    else:
        run_aggregate(args)


if __name__ == "__main__":
    main()
