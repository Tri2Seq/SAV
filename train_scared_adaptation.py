"""Fine-tune StereoAnyVideo on the official SCARED training split."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models.optical_flow import (
    Raft_Small_Weights,
    raft_small,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stereoanyvideo.datasets.endo_datasets import SCAREDDataset, SCARED_ROOT
from stereoanyvideo.models.core.lora import (
    LoRALinear,
    inject_vda_attention_lora,
)
from stereoanyvideo.models.core.dares_graft import apply_dares_graft
from stereoanyvideo.models.core.vda_head_graft import apply_vda_ac_head
from stereoanyvideo.models.core.material_radiance import (
    material_radiance_counterfactual,
)
from stereoanyvideo.models.core.stereoanyvideo import StereoAnyVideo
from stereoanyvideo.models.core.surface_radiance import (
    surface_coupled_radiance,
)
from stereoanyvideo.train_utils.losses import sequence_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--vda_checkpoint", type=Path)
    parser.add_argument("--vda_encoder_checkpoint", type=Path)
    parser.add_argument("--dares_graft_checkpoint", type=Path)
    parser.add_argument("--vda_ac_checkpoint", type=Path)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--sample_len", type=int, default=12)
    parser.add_argument("--crop_size", type=int, nargs=2, default=[192, 320])
    parser.add_argument("--train_iters", type=int, default=6)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data_root", type=Path, default=Path(SCARED_ROOT))
    parser.add_argument(
        "--dataset_ids",
        type=int,
        nargs="+",
        default=list(range(1, 8)),
    )
    parser.add_argument("--mixed_precision", action="store_true")
    parser.add_argument(
        "--depth_backbone",
        choices=(
            "vda",
            "vda_base",
            "vda_static",
            "vda_static_fusion",
            "vda_wide",
            "streamvggt",
            "cut3r",
        ),
        default="vda",
    )
    parser.add_argument(
        "--vda_base_checkpoint",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/"
            "weights/video_depth_anything/video_depth_anything_vitb.pth"
        ),
    )
    parser.add_argument(
        "--vda_static_checkpoint",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/"
            "weights/depth_anything_v2_vits.pth"
        ),
    )
    parser.add_argument(
        "--streamvggt_state_mode",
        choices=("ordered", "no_history", "singleton"),
        default="ordered",
    )
    parser.add_argument(
        "--streamvggt_source",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/"
            "StreamVGGT"
        ),
    )
    parser.add_argument(
        "--streamvggt_checkpoint",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/"
            "weights/streamvggt/model.safetensors"
        ),
    )
    parser.add_argument(
        "--cut3r_state_mode",
        choices=("stateful", "reset_history"),
        default="stateful",
    )
    parser.add_argument(
        "--cut3r_source",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/CUT3R"
        ),
    )
    parser.add_argument(
        "--cut3r_checkpoint",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/"
            "weights/cut3r/cut3r_512_dpt_4_64.pth"
        ),
    )
    parser.add_argument("--radiometric_aug_strength", type=float, default=0.0)
    parser.add_argument(
        "--surface_radiance_strengths",
        type=float,
        nargs="+",
        default=[],
    )
    parser.add_argument(
        "--surface_radiance_mode",
        choices=("full", "shared", "shuffled"),
        default="full",
    )
    parser.add_argument("--trajectory_projection_weight", type=float, default=0.0)
    parser.add_argument("--trajectory_low_modes", type=int, default=2)
    parser.add_argument("--full_teacher_distill_weight", type=float, default=0.0)
    parser.add_argument("--temporal_delta_weight", type=float, default=0.0)
    parser.add_argument(
        "--temporal_delta_mode",
        choices=("disparity", "log_disparity"),
        default="disparity",
    )
    parser.add_argument("--temporal_delta_trim_quantile", type=float, default=1.0)
    parser.add_argument("--temporal_delta_tail_coupling", action="store_true")
    parser.add_argument(
        "--motion_aligned_temporal_weight", type=float, default=0.0
    )
    parser.add_argument("--motion_flow_updates", type=int, default=6)
    parser.add_argument(
        "--motion_flow_control",
        choices=("correct", "identity", "temporal_shuffle"),
        default="correct",
    )
    parser.add_argument(
        "--motion_increment_target",
        choices=(
            "ground_truth",
            "zero",
            "centered_ground_truth",
            "centered_zero",
            "reliability_shrinkage",
            "shuffled_reliability",
        ),
        default="ground_truth",
    )
    parser.add_argument(
        "--privileged_transport_distillation",
        choices=("none", "raw", "correct", "identity", "shuffled"),
        default="none",
    )
    parser.add_argument(
        "--material_radiance_commutation",
        choices=("none", "paired_clean", "augmentation", "correct", "shuffled"),
        default="none",
    )
    parser.add_argument(
        "--temporal_aux_scope", choices=("final", "all"), default="final"
    )
    parser.add_argument("--disparity_tail_weight", type=float, default=0.0)
    parser.add_argument(
        "--range_aux_scope", choices=("final", "all"), default="final"
    )
    parser.add_argument("--photometric_hard_weight", type=float, default=0.0)
    parser.add_argument("--surface_gradient_weight", type=float, default=0.0)
    parser.add_argument(
        "--surface_gradient_mode",
        choices=("disparity", "log_disparity", "inverse_disparity"),
        default="disparity",
    )
    parser.add_argument(
        "--surface_gradient_scales", type=int, nargs="+", default=[1]
    )
    parser.add_argument("--surface_curvature_weight", type=float, default=0.0)
    parser.add_argument(
        "--surface_aux_scope", choices=("final", "all"), default="final"
    )
    parser.add_argument("--task_direction_base", type=Path)
    parser.add_argument(
        "--task_direction_scope",
        choices=("spatial", "fnet", "evidence"),
        default="spatial",
    )
    parser.add_argument(
        "--task_direction_constraint",
        choices=("halfspace", "tangent"),
        default="halfspace",
    )
    parser.add_argument(
        "--adaptation_mode",
        choices=(
            "full_core",
            "full_vda",
            "vda_lora",
            "correlation_adapter",
            "igev_geometry",
            "spatial_frontend",
            "temporal_recovery",
            "upsampler",
        ),
        default="full_core",
    )
    parser.add_argument("--correlation_adapter_rank", type=int, default=8)
    parser.add_argument("--vda_lora_rank", type=int, default=8)
    parser.add_argument("--vda_lora_alpha", type=float, default=16.0)
    parser.add_argument("--dichromatic_correlation", action="store_true")
    parser.add_argument("--normalized_correlation", action="store_true")
    parser.add_argument("--raw_correlation_gain", action="store_true")
    parser.add_argument("--correlation_evidence_lr", type=float)
    parser.add_argument("--igev_geometry_checkpoint", type=Path)
    parser.add_argument("--igev_geometry_lr", type=float)
    parser.add_argument(
        "--openstereo_root",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/OpenStereo"
        ),
    )
    parser.add_argument("--radiometric_transport_gate", action="store_true")
    parser.add_argument(
        "--candidate_radiometric_transport",
        action="store_true",
    )
    parser.add_argument("--one_cycle", action="store_true")
    parser.add_argument(
        "--upsampling_mode",
        choices=("native", "spatial_center", "spatial_marginal"),
        default="native",
    )
    parser.add_argument(
        "--split_file",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/EndoDAV/"
            "splits/scared_video/train_files.txt"
        ),
    )
    return parser.parse_args()


def load_checkpoint(model: StereoAnyVideo, path: Path) -> None:
    state = torch.load(path, map_location="cpu")
    if "model" in state:
        state = state["model"]
    if "state_dict" in state:
        state = state["state_dict"]
    if next(iter(state)).startswith("module."):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)


def model_state_sha256(model: StereoAnyVideo) -> str:
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        tensor = value.detach().cpu().contiguous()
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def module_state_sha256(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def checkpoint_state(path: Path) -> dict[str, torch.Tensor]:
    state = torch.load(path, map_location="cpu")
    if "model" in state:
        state = state["model"]
    if "state_dict" in state:
        state = state["state_dict"]
    if next(iter(state)).startswith("module."):
        state = {
            key.removeprefix("module."): value
            for key, value in state.items()
        }
    return state


def build_task_direction(
    model: StereoAnyVideo,
    base_path: Path,
    scope: str,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    prefixes = {
        "spatial": ("fnet.", "depthnet.conv.", "corr_mlp."),
        "fnet": ("fnet.",),
        "evidence": ("depthnet.conv.", "corr_mlp."),
    }[scope]
    base_state = checkpoint_state(base_path)
    direction = []
    for name, parameter in model.named_parameters():
        if not name.startswith(prefixes):
            continue
        base = base_state[name].to(
            device=parameter.device,
            dtype=parameter.dtype,
        )
        vector = parameter.detach().clone() - base
        direction.append((parameter, base, vector))
    if not direction:
        raise RuntimeError(f"No task-direction parameters selected for {scope}")
    energy = sum(vector.double().square().sum() for _, _, vector in direction)
    if float(energy) <= 0:
        raise RuntimeError("Source checkpoint has a zero task direction")
    return direction


@torch.no_grad()
def project_task_direction(
    direction: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    constraint: str,
) -> tuple[float, float]:
    numerator = sum(
        ((parameter - base).double() * vector.double()).sum()
        for parameter, base, vector in direction
    )
    denominator = sum(
        vector.double().square().sum()
        for _, _, vector in direction
    )
    coefficient = numerator / denominator
    one = coefficient.new_tensor(1.0)
    target = one if constraint == "tangent" else torch.maximum(coefficient, one)
    correction = target - coefficient
    if float(correction) != 0:
        for parameter, _, vector in direction:
            parameter.add_(correction.to(parameter.dtype) * vector)
    return float(coefficient), float(target)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(args: argparse.Namespace) -> DataLoader:
    augmentation = {
        "crop_size": args.crop_size,
        "min_scale": -0.1,
        "max_scale": 0.2,
        "do_flip": False,
        "yjitter": False,
        "saturation_range": [0.8, 1.2],
        "gamma": [0.9, 1.1],
    }
    dataset = SCAREDDataset(
        aug_params=augmentation,
        root=args.data_root,
        split="train",
        dataset_ids=args.dataset_ids,
        sample_len=args.sample_len,
        only_first_n_samples=1,
        sequence_keys=read_endodav_split(args.split_file),
    )
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(args.seed),
    )


def read_endodav_split(path: Path) -> set[tuple[int, int]]:
    keys = set()
    for line in path.read_text().splitlines():
        match = re.search(r"dataset(\d+)/keyframe(\d+)", line)
        if match:
            keys.add((int(match.group(1)), int(match.group(2))))
    if not keys:
        raise ValueError(f"No SCARED sequence keys found in {path}")
    return keys


def trainable_parameters(
    model: StereoAnyVideo,
    adaptation_mode: str,
    vda_lora_rank: int,
    vda_lora_alpha: float,
):
    if adaptation_mode == "full_vda":
        return list(model.parameters())

    if adaptation_mode in ("spatial_frontend", "temporal_recovery"):
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        if adaptation_mode == "spatial_frontend":
            modules = (model.fnet, model.depthnet.conv, model.corr_mlp)
        else:
            modules = (model.cnet, model.update_block)
        for module in modules:
            for parameter in module.parameters():
                parameter.requires_grad_(True)
        return [
            parameter for parameter in model.parameters()
            if parameter.requires_grad
        ]
    if adaptation_mode == "upsampler":
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in model.update_block.mask3d.parameters():
            parameter.requires_grad_(True)
        return list(model.update_block.mask3d.parameters())

    if adaptation_mode == "correlation_adapter":
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in model.correlation_adapter.parameters():
            parameter.requires_grad_(True)
        return [
            parameter for parameter in model.parameters()
            if parameter.requires_grad
        ]
    if adaptation_mode == "igev_geometry":
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.igev_geometry_projection.weight.requires_grad_(True)
        return list(model.igev_geometry_projection.parameters())

    if adaptation_mode == "vda_lora":
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        names = inject_vda_attention_lora(
            model.depthnet.depthanything,
            rank=vda_lora_rank,
            alpha=vda_lora_alpha,
        )
        if not names:
            raise RuntimeError("No VDA attention layers were selected for LoRA")
        for module in model.modules():
            if isinstance(module, LoRALinear):
                module.down.weight.requires_grad_(True)
                module.up.weight.requires_grad_(True)
        for module in (model.depthnet.conv, model.corr_mlp):
            for parameter in module.parameters():
                parameter.requires_grad_(True)
        print(f"lora_layers={len(names)}", flush=True)
        return [parameter for parameter in model.parameters() if parameter.requires_grad]

    for parameter in model.depthnet.depthanything.parameters():
        parameter.requires_grad_(False)
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def supervised_sequence_loss(
    predictions: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    loss = predictions.new_zeros(())
    epes = []
    for frame_index in range(target.shape[1]):
        frame_loss, metrics = sequence_loss(
            predictions[:, frame_index],
            target[:, frame_index, 0],
            valid[:, frame_index],
        )
        loss = loss + frame_loss / target.shape[1]
        epes.append(metrics["epe"])
    return loss, float(np.mean(epes))


def batch_loss(
    model: StereoAnyVideo,
    teacher: StereoAnyVideo | None,
    motion_model: torch.nn.Module | None,
    batch: dict[str, torch.Tensor],
    train_iters: int,
    radiometric_aug_strength: float,
    trajectory_projection_weight: float,
    trajectory_low_modes: int,
    full_teacher_distill_weight: float,
    temporal_delta_weight: float,
    temporal_delta_mode: str,
    temporal_delta_trim_quantile: float,
    temporal_delta_tail_coupling: bool,
    motion_aligned_temporal_weight: float,
    motion_flow_updates: int,
    motion_flow_control: str,
    motion_increment_target: str,
    privileged_transport_distillation: str,
    material_radiance_commutation: str,
    temporal_aux_scope: str,
    disparity_tail_weight: float,
    range_aux_scope: str,
    photometric_hard_weight: float,
    surface_gradient_weight: float,
    surface_gradient_mode: str,
    surface_gradient_scales: list[int],
    surface_curvature_weight: float,
    surface_aux_scope: str,
    surface_radiance_strength: float | None,
    surface_radiance_mode: str,
    radiance_seed: int,
) -> tuple[torch.Tensor, float, dict[str, float]]:
    clean_images = batch["img"].cuda(non_blocking=True)
    images = clean_images
    if radiometric_aug_strength > 0:
        images = apply_temporal_radiometric_field(
            images, radiometric_aug_strength
        )
    target = batch["disp"].cuda(non_blocking=True)
    valid = batch["valid_disp"].cuda(non_blocking=True)
    if surface_radiance_strength is not None:
        images, _ = surface_coupled_radiance(
            images,
            target[:, :, 0, 0],
            strength=surface_radiance_strength,
            seed=radiance_seed,
            mode=surface_radiance_mode,
        )
    predictions = model(
        images[:, :, 0],
        images[:, :, 1],
        iters=train_iters,
        test_mode=False,
    )
    loss, clean_epe = supervised_sequence_loss(predictions, target, valid)
    final_epes = [clean_epe]
    mask = valid[:, :, 0].bool()
    refinement_predictions = [
        prediction.permute(1, 0, 2, 3, 4)[:, :, 0]
        for prediction in predictions
    ]
    final_prediction = refinement_predictions[-1]
    commutation_loss = final_prediction.new_zeros(())
    counterfactual_epe = clean_epe
    counterfactual_discrepancy = final_prediction.new_zeros(())
    counterfactual_support = final_prediction.new_zeros(())
    if material_radiance_commutation != "none":
        counterfactual_images = clean_images.clone()
        if material_radiance_commutation != "paired_clean":
            if motion_model is None:
                raise RuntimeError(
                    "Material radiance commutation needs a motion model"
                )
            center = clean_images.shape[1] // 2
            source = center - 1 if radiance_seed % 2 else center + 1
            normalized_left = clean_images[:, :, 0] / 255.0
            target_to_source = estimate_motion_flow(
                motion_model,
                normalized_left[:, center],
                normalized_left[:, source],
                motion_flow_updates,
            )
            source_to_target = estimate_motion_flow(
                motion_model,
                normalized_left[:, source],
                normalized_left[:, center],
                motion_flow_updates,
            )
            counterfactual_right, renderer = (
                material_radiance_counterfactual(
                    normalized_left[:, center],
                    clean_images[:, center, 1] / 255.0,
                    normalized_left[:, source],
                    clean_images[:, source, 1] / 255.0,
                    target[:, center, 0, 0],
                    target[:, source, 0, 0],
                    mask[:, center],
                    mask[:, source],
                    target_to_source,
                    source_to_target,
                    shuffled=(
                        material_radiance_commutation == "shuffled"
                    ),
                )
            )
            counterfactual_images[:, center, 1] = (
                255.0 * counterfactual_right
            )
            counterfactual_support = (
                renderer["left_support"].float().mean()
            )
        counterfactual_predictions = model(
            counterfactual_images[:, :, 0],
            counterfactual_images[:, :, 1],
            iters=train_iters,
            test_mode=False,
        )
        counterfactual_loss, counterfactual_epe = supervised_sequence_loss(
            counterfactual_predictions, target, valid
        )
        loss = 0.5 * (loss + counterfactual_loss)
        counterfactual_final = counterfactual_predictions[-1].permute(
            1, 0, 2, 3, 4
        )[:, :, 0]
        counterfactual_discrepancy = (
            counterfactual_final - final_prediction
        ).abs()[mask].mean()
        if material_radiance_commutation in ("correct", "shuffled"):
            commutation_loss = counterfactual_discrepancy
            loss = loss + commutation_loss
    projection_loss = final_prediction.new_zeros(())
    distill_loss = final_prediction.new_zeros(())
    temporal_delta_loss = final_prediction.new_zeros(())
    motion_aligned_temporal_loss = final_prediction.new_zeros(())
    disparity_tail_loss = final_prediction.new_zeros(())
    photometric_hard_loss = final_prediction.new_zeros(())
    surface_gradient_loss = final_prediction.new_zeros(())
    surface_curvature_loss = final_prediction.new_zeros(())
    privileged_distill_loss = final_prediction.new_zeros(())
    teacher_prediction = None
    if teacher is not None:
        with torch.no_grad():
            teacher_prediction = teacher(
                clean_images[:, :, 0],
                clean_images[:, :, 1],
                iters=train_iters,
                test_mode=True,
            ).permute(1, 0, 2, 3, 4)[:, :, 0]
        if privileged_transport_distillation != "none":
            center = images.shape[1] // 2
            privileged_target, privileged_valid = (
                privileged_transport_target(
                    motion_model,
                    clean_images[:, :, 0],
                    teacher_prediction,
                    motion_flow_updates,
                    privileged_transport_distillation,
                )
            )
            privileged_flow_target = privileged_target[:, None]
            privileged_distill_loss, metrics = sequence_loss(
                predictions[:, center],
                privileged_flow_target,
                valid[:, center].bool() & privileged_valid[:, None],
            )
            loss = privileged_distill_loss
            final_epes = [metrics["epe"]]
        correction = final_prediction - teacher_prediction
        if trajectory_projection_weight > 0:
            high_frequency = correction - low_frequency_projection(
                correction, trajectory_low_modes
            )
            projection_loss = high_frequency.abs().mean()
            loss = loss + trajectory_projection_weight * projection_loss
        if full_teacher_distill_weight > 0:
            distill_loss = correction.abs().mean()
            loss = loss + full_teacher_distill_weight * distill_loss
    target_disparity = target[:, :, 0, 0]
    if temporal_delta_weight > 0:
        temporal_weights = None
        if temporal_delta_tail_coupling:
            temporal_weights = normalized_masked_weights(
                target_disparity, mask
            )
        temporal_delta_loss = torch.stack(
            [
                temporal_increment_loss(
                    auxiliary_prediction,
                    target_disparity,
                    mask,
                    mode=temporal_delta_mode,
                    trim_quantile=temporal_delta_trim_quantile,
                    weights=temporal_weights,
                )
                for auxiliary_prediction in auxiliary_predictions(
                    refinement_predictions, temporal_aux_scope
                )
            ]
        ).mean()
        loss = loss + temporal_delta_weight * temporal_delta_loss
    if motion_aligned_temporal_weight > 0:
        if motion_model is None:
            raise RuntimeError("Motion model is required for aligned loss")
        motion_aligned_temporal_loss = motion_increment_loss(
            motion_model,
            clean_images[:, :, 0],
            final_prediction,
            target_disparity,
            mask,
            motion_flow_updates,
            motion_flow_control,
            motion_increment_target,
        )
        loss = (
            loss
            + motion_aligned_temporal_weight
            * motion_aligned_temporal_loss
        )
    if disparity_tail_weight > 0:
        tail_weights = normalized_masked_weights(target_disparity, mask)
        disparity_tail_loss = torch.stack(
            [
                centered_weighted_loss(
                    (auxiliary_prediction - target_disparity).abs(),
                    tail_weights,
                    mask,
                )
                for auxiliary_prediction in auxiliary_predictions(
                    refinement_predictions, range_aux_scope
                )
            ]
        ).mean()
        loss = loss + disparity_tail_weight * disparity_tail_loss
    if photometric_hard_weight != 0:
        discrepancy = stereo_discrepancy_at_target(
            clean_images, target_disparity
        )
        photometric_weights = normalized_masked_weights(discrepancy, mask)
        photometric_hard_loss = centered_weighted_loss(
            (final_prediction - target_disparity).abs(),
            photometric_weights,
            mask,
        )
        loss = loss + photometric_hard_weight * photometric_hard_loss
    if surface_gradient_weight > 0:
        surface_gradient_loss = torch.stack(
            [
                spatial_gradient_loss(
                    auxiliary_prediction,
                    target_disparity,
                    mask,
                    mode=surface_gradient_mode,
                    scales=surface_gradient_scales,
                )
                for auxiliary_prediction in auxiliary_predictions(
                    refinement_predictions, surface_aux_scope
                )
            ]
        ).mean()
        loss = loss + surface_gradient_weight * surface_gradient_loss
    if surface_curvature_weight > 0:
        surface_curvature_loss = torch.stack(
            [
                spatial_curvature_loss(
                    auxiliary_prediction, target_disparity, mask
                )
                for auxiliary_prediction in auxiliary_predictions(
                    refinement_predictions, surface_aux_scope
                )
            ]
        ).mean()
        loss = loss + surface_curvature_weight * surface_curvature_loss
    stats = {
        "prediction_median": float(final_prediction[mask].median()),
        "target_median": float(target_disparity[mask].median()),
        "trajectory_projection_loss": float(projection_loss.detach()),
        "full_teacher_distill_loss": float(distill_loss.detach()),
        "temporal_delta_loss": float(temporal_delta_loss.detach()),
        "motion_aligned_temporal_loss": float(
            motion_aligned_temporal_loss.detach()
        ),
        "privileged_transport_distill_loss": float(
            privileged_distill_loss.detach()
        ),
        "material_radiance_commutation_loss": float(
            commutation_loss.detach()
        ),
        "counterfactual_epe": counterfactual_epe,
        "counterfactual_prediction_discrepancy": float(
            counterfactual_discrepancy.detach()
        ),
        "counterfactual_support": float(counterfactual_support.detach()),
        "disparity_tail_loss": float(disparity_tail_loss.detach()),
        "photometric_hard_loss": float(photometric_hard_loss.detach()),
        "surface_gradient_loss": float(surface_gradient_loss.detach()),
        "surface_curvature_loss": float(surface_curvature_loss.detach()),
    }
    return loss, float(np.mean(final_epes)), stats


def temporal_increment_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    mode: str = "disparity",
    trim_quantile: float = 1.0,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    if not 0 < trim_quantile <= 1:
        raise ValueError("trim_quantile must be in (0, 1]")
    pair_valid = valid[:, 1:] & valid[:, :-1]
    if mode == "log_disparity":
        prediction = prediction.clamp_min(1e-3).log()
        target = target.clamp_min(1e-3).log()
    elif mode != "disparity":
        raise ValueError(f"Unknown temporal increment mode: {mode}")
    target_increment = target[:, 1:] - target[:, :-1]
    if trim_quantile < 1:
        threshold = torch.quantile(
            target_increment.abs()[pair_valid].detach(),
            trim_quantile,
        )
        pair_valid = pair_valid & (target_increment.abs() <= threshold)
    error = (
        (prediction[:, 1:] - prediction[:, :-1])
        - target_increment
    ).abs()
    if weights is not None:
        pair_weights = 0.5 * (weights[:, 1:] + weights[:, :-1])
        pair_weights = pair_weights / pair_weights[pair_valid].mean().clamp_min(
            1e-6
        )
        error = error * pair_weights
    return error[pair_valid].mean()


def warp_previous(
    previous: torch.Tensor,
    current_to_previous: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    squeeze_channel = previous.ndim == 3
    if squeeze_channel:
        previous = previous[:, None]
    _, _, height, width = current_to_previous.shape
    yy, xx = torch.meshgrid(
        torch.arange(height, device=previous.device),
        torch.arange(width, device=previous.device),
        indexing="ij",
    )
    x = xx[None] + current_to_previous[:, 0]
    y = yy[None] + current_to_previous[:, 1]
    valid = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    grid = torch.stack(
        (
            2.0 * x / max(width - 1, 1) - 1.0,
            2.0 * y / max(height - 1, 1) - 1.0,
        ),
        dim=-1,
    )
    warped = F.grid_sample(
        previous,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    if squeeze_channel:
        warped = warped[:, 0]
    return warped, valid


def controlled_motion_flow(
    flow: torch.Tensor,
    frames: int,
    flow_control: str,
) -> torch.Tensor:
    if flow_control == "identity":
        return torch.zeros_like(flow)
    if flow_control == "temporal_shuffle":
        if frames < 3:
            raise ValueError("Temporal flow shuffle needs at least 3 frames")
        return torch.roll(flow, shifts=1, dims=1)
    if flow_control != "correct":
        raise ValueError(f"Unknown motion flow control: {flow_control}")
    return flow


def estimate_motion_flow(
    motion_model: torch.nn.Module,
    first_images: torch.Tensor,
    second_images: torch.Tensor,
    flow_updates: int,
) -> torch.Tensor:
    transforms = Raft_Small_Weights.DEFAULT.transforms()
    flows = []
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
        for start in range(0, len(first_images), 4):
            first, second = transforms(
                first_images[start : start + 4].float(),
                second_images[start : start + 4].float(),
            )
            flows.append(
                motion_model(
                    first,
                    second,
                    num_flow_updates=flow_updates,
                )[-1]
            )
    return torch.cat(flows)


def privileged_transport_target(
    motion_model: torch.nn.Module | None,
    left_images: torch.Tensor,
    teacher_prediction: torch.Tensor,
    flow_updates: int,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, frames, _, height, width = left_images.shape
    if frames != 5:
        raise ValueError("Privileged transport distillation needs 5 frames")
    center = frames // 2
    center_prediction = teacher_prediction[:, center]
    if mode == "raw":
        valid = torch.isfinite(center_prediction) & (center_prediction > 0)
        return center_prediction, valid
    if motion_model is None:
        raise RuntimeError("Privileged transport needs a motion model")

    source_indices = (0, 1, 3, 4)
    normalized = left_images / 255.0
    center_images = normalized[:, center : center + 1].expand(
        -1, len(source_indices), -1, -1, -1
    ).flatten(0, 1)
    source_images = normalized[:, source_indices].flatten(0, 1)
    flow = estimate_motion_flow(
        motion_model, center_images, source_images, flow_updates
    ).reshape(batch, len(source_indices), 2, height, width)
    reverse_flow = estimate_motion_flow(
        motion_model, source_images, center_images, flow_updates
    ).reshape(batch, len(source_indices), 2, height, width)

    if mode == "identity":
        flow = torch.zeros_like(flow)
        reverse_flow = torch.zeros_like(reverse_flow)
    elif mode == "shuffled":
        cached = getattr(motion_model, "_privileged_flow_cache", None)
        motion_model._privileged_flow_cache = (
            flow.detach().clone(),
            reverse_flow.detach().clone(),
        )
        if cached is None:
            flow = torch.roll(flow, shifts=1, dims=1)
            reverse_flow = torch.roll(
                reverse_flow, shifts=1, dims=1
            )
        else:
            flow, reverse_flow = cached
    elif mode != "correct":
        raise ValueError(f"Unknown privileged transport mode: {mode}")

    numerator = center_prediction.clone()
    denominator = torch.ones_like(center_prediction)
    for source_position, source_index in enumerate(source_indices):
        current_flow = flow[:, source_position]
        warped, flow_valid = warp_previous(
            teacher_prediction[:, source_index], current_flow
        )
        warped_reverse, cycle_valid = warp_previous(
            reverse_flow[:, source_position], current_flow
        )
        cycle_error = torch.linalg.vector_norm(
            current_flow + warped_reverse, dim=1
        )
        confidence = torch.exp(-cycle_error)
        confidence = (
            confidence
            * flow_valid
            * cycle_valid
            * torch.isfinite(warped)
            * (warped > 0)
        )
        time_offset = source_index - center
        time_weight = float(np.exp(-0.5 * time_offset**2))
        weight = time_weight * confidence
        numerator = numerator + weight * warped
        denominator = denominator + weight
    target = numerator / denominator.clamp_min(1e-6)
    valid = torch.isfinite(target) & (target > 0)
    return target, valid


def motion_increment_loss(
    motion_model: torch.nn.Module,
    left_images: torch.Tensor,
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    flow_updates: int,
    flow_control: str,
    increment_target: str,
) -> torch.Tensor:
    batch, frames, _, height, width = left_images.shape
    current = (left_images[:, 1:] / 255.0).flatten(0, 1)
    previous = (left_images[:, :-1] / 255.0).flatten(0, 1)
    flow = estimate_motion_flow(
        motion_model, current, previous, flow_updates
    ).reshape(
        batch, frames - 1, 2, height, width
    )
    flow = controlled_motion_flow(flow, frames, flow_control)
    flow = flow.flatten(0, 1)
    warped_prediction, flow_valid = warp_previous(
        prediction[:, :-1].flatten(0, 1), flow
    )
    warped_target, _ = warp_previous(
        target[:, :-1].flatten(0, 1), flow
    )
    warped_valid, _ = warp_previous(
        valid[:, :-1].float().flatten(0, 1), flow
    )
    current_prediction = prediction[:, 1:].flatten(0, 1)
    current_target = target[:, 1:].flatten(0, 1)
    pair_valid = (
        valid[:, 1:].flatten(0, 1)
        & flow_valid
        & (warped_valid > 0.999)
    )
    prediction_increment = current_prediction - warped_prediction
    if increment_target in ("ground_truth", "zero"):
        if increment_target == "ground_truth":
            target_increment = current_target - warped_target
        else:
            target_increment = torch.zeros_like(prediction_increment)
        error = (prediction_increment - target_increment).abs()
        return error[pair_valid].mean()

    if frames < 3:
        raise ValueError(
            "Centered motion increment targets need at least 3 frames"
        )
    reverse_flow = estimate_motion_flow(
        motion_model, previous, current, flow_updates
    ).reshape(
        batch, frames - 1, 2, height, width
    )
    reverse_flow = controlled_motion_flow(
        reverse_flow, frames, flow_control
    )
    backward = flow.reshape(
        batch, frames - 1, 2, height, width
    )[:, :-1].flatten(0, 1)
    forward = reverse_flow[:, 1:].flatten(0, 1)
    reverse_for_cycle = reverse_flow[:, :-1].flatten(0, 1)

    centered_prediction_increment = prediction_increment.reshape(
        batch, frames - 1, height, width
    )[:, :-1].flatten(0, 1)
    centered_target = target[:, 1:-1].flatten(0, 1)
    centered_warped_target = warped_target.reshape(
        batch, frames - 1, height, width
    )[:, :-1].flatten(0, 1)
    next_target, next_flow_valid = warp_previous(
        target[:, 2:].flatten(0, 1), forward
    )
    next_valid, _ = warp_previous(
        valid[:, 2:].float().flatten(0, 1), forward
    )
    centered_valid = pair_valid.reshape(
        batch, frames - 1, height, width
    )[:, :-1].flatten(0, 1)
    centered_valid = (
        centered_valid
        & next_flow_valid
        & (next_valid > 0.999)
    )

    backward_increment = centered_target - centered_warped_target
    if increment_target == "centered_ground_truth":
        target_increment = backward_increment
    elif increment_target == "centered_zero":
        target_increment = torch.zeros_like(backward_increment)
    elif increment_target in (
        "reliability_shrinkage",
        "shuffled_reliability",
    ):
        forward_increment = next_target - centered_target
        signal = 0.5 * (backward_increment + forward_increment)
        noise = 0.5 * (backward_increment - forward_increment)
        warped_reverse, cycle_valid = warp_previous(
            reverse_for_cycle, backward
        )
        cycle_error = torch.linalg.vector_norm(
            backward + warped_reverse, dim=1
        )
        cycle_confidence = torch.exp(-cycle_error)
        reliability = (
            cycle_confidence
            * signal.square()
            / (signal.square() + noise.square() + 1e-6)
        )
        centered_valid = centered_valid & cycle_valid
        if increment_target == "shuffled_reliability":
            valid_reliability = reliability[centered_valid]
            generator = torch.Generator(
                device=reliability.device
            ).manual_seed(0)
            permutation = torch.randperm(
                len(valid_reliability),
                generator=generator,
                device=reliability.device,
            )
            reliability = reliability.clone()
            reliability[centered_valid] = valid_reliability[permutation]
        target_increment = reliability * backward_increment
    else:
        raise ValueError(
            f"Unknown motion increment target: {increment_target}"
        )
    error = (
        centered_prediction_increment - target_increment
    ).abs()
    return error[centered_valid].mean()


def auxiliary_predictions(
    predictions: list[torch.Tensor],
    scope: str,
) -> list[torch.Tensor]:
    if scope == "final":
        return predictions[-1:]
    if scope == "all":
        return predictions
    raise ValueError(f"Unknown auxiliary scope: {scope}")


def normalized_masked_weights(
    signal: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Map a non-negative signal to stable [0.5, 2] weights of mean one."""
    scale = signal[valid].median().clamp_min(1e-6)
    weights = (signal / scale).clamp(0.5, 2.0)
    return weights / weights[valid].mean().clamp_min(1e-6)


def centered_weighted_loss(
    error: torch.Tensor,
    weights: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """A zero-mean reweighting term, avoiding a hidden global LR increase."""
    return ((weights[valid] - 1.0) * error[valid]).mean()


def stereo_discrepancy_at_target(
    images: torch.Tensor,
    disparity: torch.Tensor,
) -> torch.Tensor:
    """Brightness discrepancy at the GT right-to-left correspondence."""
    batch, frames, _, _, height, width = images.shape
    left = images[:, :, 0].mean(dim=2) / 255.0
    right = images[:, :, 1].mean(dim=2) / 255.0
    ys, xs = torch.meshgrid(
        torch.arange(height, device=images.device, dtype=images.dtype),
        torch.arange(width, device=images.device, dtype=images.dtype),
        indexing="ij",
    )
    sample_x = xs.view(1, 1, height, width) - disparity
    grid_x = 2.0 * sample_x / max(width - 1, 1) - 1.0
    grid_y = 2.0 * ys.view(1, 1, height, width) / max(height - 1, 1) - 1.0
    grid = torch.stack(
        (grid_x, grid_y.expand(batch, frames, -1, -1)), dim=-1
    )
    warped_right = F.grid_sample(
        right.flatten(0, 1).unsqueeze(1),
        grid.flatten(0, 1),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).unflatten(0, (batch, frames))[:, :, 0]
    return (left - warped_right).abs()


def spatial_gradient_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    mode: str = "disparity",
    scales: list[int] | tuple[int, ...] = (1,),
) -> torch.Tensor:
    if mode == "log_disparity":
        prediction = prediction.clamp_min(1e-3).log()
        target = target.clamp_min(1e-3).log()
    elif mode == "inverse_disparity":
        normalization = target[valid].median()
        prediction = normalization / prediction.clamp_min(1e-3)
        target = normalization / target.clamp_min(1e-3)
    elif mode != "disparity":
        raise ValueError(f"Unknown surface gradient mode: {mode}")
    if not scales or any(scale < 1 for scale in scales):
        raise ValueError("surface gradient scales must be positive")
    losses = []
    for scale in scales:
        for dimension in (-1, -2):
            size = valid.shape[dimension] - scale
            if size <= 0:
                raise ValueError(
                    f"surface gradient scale {scale} exceeds spatial size"
                )
            current_prediction = torch.narrow(
                prediction, dimension, scale, size
            )
            previous_prediction = torch.narrow(
                prediction, dimension, 0, size
            )
            current_target = torch.narrow(target, dimension, scale, size)
            previous_target = torch.narrow(target, dimension, 0, size)
            current_valid = torch.narrow(valid, dimension, scale, size)
            previous_valid = torch.narrow(valid, dimension, 0, size)
            gradient_valid = current_valid & previous_valid
            prediction_gradient = (
                current_prediction - previous_prediction
            ) / scale
            target_gradient = (current_target - previous_target) / scale
            losses.append(
                (prediction_gradient - target_gradient)
                .abs()[gradient_valid]
                .mean()
            )
    return torch.stack(losses).mean()


def spatial_curvature_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    losses = []
    for dimension in (-1, -2):
        size = valid.shape[dimension] - 2
        previous_prediction = torch.narrow(prediction, dimension, 0, size)
        current_prediction = torch.narrow(prediction, dimension, 1, size)
        next_prediction = torch.narrow(prediction, dimension, 2, size)
        previous_target = torch.narrow(target, dimension, 0, size)
        current_target = torch.narrow(target, dimension, 1, size)
        next_target = torch.narrow(target, dimension, 2, size)
        curvature_error = (
            next_prediction - 2 * current_prediction + previous_prediction
            - (next_target - 2 * current_target + previous_target)
        ).abs()
        curvature_valid = (
            torch.narrow(valid, dimension, 0, size)
            & torch.narrow(valid, dimension, 1, size)
            & torch.narrow(valid, dimension, 2, size)
        )
        losses.append(curvature_error[curvature_valid].mean())
    return torch.stack(losses).mean()


def low_frequency_projection(
    trajectory: torch.Tensor, num_modes: int
) -> torch.Tensor:
    """Project a BxTxHxW trajectory onto its lowest orthonormal DCT modes."""
    frames = trajectory.shape[1]
    if not 1 <= num_modes <= frames:
        raise ValueError(
            f"trajectory_low_modes must be in [1, {frames}], got {num_modes}"
        )
    times = torch.arange(
        frames, device=trajectory.device, dtype=trajectory.dtype
    )
    modes = torch.arange(
        num_modes, device=trajectory.device, dtype=trajectory.dtype
    )
    basis = torch.cos(
        torch.pi * (times[:, None] + 0.5) * modes[None] / frames
    )
    basis[:, 0] *= frames ** -0.5
    if num_modes > 1:
        basis[:, 1:] *= (2.0 / frames) ** 0.5
    coefficients = torch.einsum("tk,bthw->bkhw", basis, trajectory)
    return torch.einsum("tk,bkhw->bthw", basis, coefficients)


def apply_temporal_radiometric_field(
    images: torch.Tensor, strength: float
) -> torch.Tensor:
    """Apply a smooth, slowly varying right-view log-gain field."""
    batch, frames, _, _, height, width = images.shape
    endpoints = torch.randn(
        batch, 2, 1, 4, 6, device=images.device, dtype=images.dtype
    )
    interpolation = torch.linspace(
        0, 1, frames, device=images.device, dtype=images.dtype
    ).view(1, frames, 1, 1, 1)
    field = (
        endpoints[:, :1] * (1 - interpolation)
        + endpoints[:, 1:] * interpolation
    )
    field = F.interpolate(
        field.flatten(0, 1),
        size=(height, width),
        mode="bicubic",
        align_corners=False,
    ).unflatten(0, (batch, frames))
    gain = torch.exp(strength * torch.tanh(field))
    output = images.clone()
    output[:, :, 1] = (output[:, :, 1] * gain).clamp(0, 255)
    return output


def save_checkpoint(
    model: StereoAnyVideo,
    optimizer: torch.optim.Optimizer,
    step: int,
    output_dir: Path,
) -> None:
    state = model.state_dict()
    external_keys = [
        key for key in state
        if "streamvggt" in key.lower() or "cut3r" in key.lower()
    ]
    if external_keys:
        raise RuntimeError(
            f"External backbone weights entered SAV checkpoint: {external_keys[:3]}"
        )
    torch.save(
        {
            "model": state,
            "optimizer": optimizer.state_dict(),
            "total_steps": step,
        },
        output_dir / f"model_{step:06d}.pth",
    )


def main() -> None:
    args = parse_args()
    if args.depth_backbone != "vda" and args.adaptation_mode == "vda_lora":
        raise ValueError("VDA LoRA requires the native VDA backbone")
    if args.radiometric_aug_strength > 0 and args.surface_radiance_strengths:
        raise ValueError(
            "image-plane and surface radiance augmentations are mutually exclusive"
        )
    if args.privileged_transport_distillation != "none":
        incompatible = (
            args.radiometric_aug_strength != 0
            or bool(args.surface_radiance_strengths)
            or args.trajectory_projection_weight != 0
            or args.full_teacher_distill_weight != 0
            or args.temporal_delta_weight != 0
            or args.motion_aligned_temporal_weight != 0
            or args.disparity_tail_weight != 0
            or args.photometric_hard_weight != 0
            or args.surface_gradient_weight != 0
            or args.surface_curvature_weight != 0
        )
        if incompatible:
            raise ValueError(
                "Privileged transport distillation replaces all other "
                "training objectives"
            )
        if args.sample_len != 5:
            raise ValueError(
                "Privileged transport distillation requires sample_len=5"
            )
    if args.material_radiance_commutation != "none":
        incompatible = (
            args.radiometric_aug_strength != 0
            or bool(args.surface_radiance_strengths)
            or args.trajectory_projection_weight != 0
            or args.full_teacher_distill_weight != 0
            or args.temporal_delta_weight != 0
            or args.motion_aligned_temporal_weight != 0
            or args.privileged_transport_distillation != "none"
            or args.disparity_tail_weight != 0
            or args.photometric_hard_weight != 0
            or args.surface_gradient_weight != 0
            or args.surface_curvature_weight != 0
        )
        if incompatible:
            raise ValueError(
                "Material radiance commutation replaces all other "
                "training objectives"
            )
        if args.sample_len != 5:
            raise ValueError(
                "Material radiance commutation requires sample_len=5"
            )
    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(
        json.dumps(vars(args), indent=2, default=str) + "\n"
    )

    loader = make_loader(args)
    model = StereoAnyVideo(mixed_precision=args.mixed_precision)
    load_checkpoint(model, args.checkpoint)
    if args.vda_checkpoint is not None:
        vda_state = torch.load(
            args.vda_checkpoint,
            map_location="cpu",
            weights_only=True,
        )
        model.depthnet.depthanything.load_state_dict(vda_state, strict=True)
    if args.vda_encoder_checkpoint is not None:
        source = torch.load(
            args.vda_encoder_checkpoint,
            map_location="cpu",
            weights_only=True,
        )
        encoder_state = {
            key.removeprefix("pretrained."): value
            for key, value in source.items()
            if key.startswith("pretrained.")
        }
        model.depthnet.depthanything.pretrained.load_state_dict(
            encoder_state,
            strict=True,
        )
        print(f"vda_encoder_tensors={len(encoder_state)}", flush=True)
    if args.dares_graft_checkpoint is not None:
        dares_state = torch.load(
            args.dares_graft_checkpoint,
            map_location="cpu",
            weights_only=True,
        )
        apply_dares_graft(model, dares_state)
    if args.vda_ac_checkpoint is not None:
        ac_state = torch.load(
            args.vda_ac_checkpoint,
            map_location="cpu",
            weights_only=True,
        )
        transferred = apply_vda_ac_head(model, ac_state)
        print(f"vda_ac_head_tensors={len(transferred)}", flush=True)
    loaded_sav_sha256 = model_state_sha256(model)
    teacher = None
    if (
        args.trajectory_projection_weight > 0
        or args.full_teacher_distill_weight > 0
        or args.privileged_transport_distillation != "none"
    ):
        teacher = copy.deepcopy(model)
        teacher.cuda().eval()
        teacher.requires_grad_(False)
    motion_model = None
    if (
        args.motion_aligned_temporal_weight > 0
        or args.privileged_transport_distillation
        in ("correct", "identity", "shuffled")
        or args.material_radiance_commutation
        in ("augmentation", "correct", "shuffled")
    ):
        motion_model = raft_small(
            weights=Raft_Small_Weights.DEFAULT,
            progress=False,
        ).cuda().eval()
        motion_model.requires_grad_(False)
    if args.adaptation_mode == "correlation_adapter":
        model.enable_correlation_adapter(args.correlation_adapter_rank)
    if (
        args.dichromatic_correlation
        or args.radiometric_transport_gate
        or args.candidate_radiometric_transport
    ):
        model.enable_dichromatic_correlation(
            transport_gate=args.radiometric_transport_gate,
            candidate_transport=args.candidate_radiometric_transport,
        )
    if args.normalized_correlation:
        model.enable_normalized_correlation()
    if args.raw_correlation_gain:
        model.enable_raw_correlation_gain()
    if args.igev_geometry_checkpoint is not None:
        model.enable_igev_geometry_evidence(
            args.igev_geometry_checkpoint,
            args.openstereo_root,
        )
    if args.depth_backbone == "vda_base":
        model.depthnet.enable_vda_base(args.vda_base_checkpoint)
    elif args.depth_backbone == "vda_static":
        model.depthnet.enable_vda_static(args.vda_static_checkpoint)
    elif args.depth_backbone == "vda_static_fusion":
        model.depthnet.enable_vda_static_fusion(args.vda_static_checkpoint)
    elif args.depth_backbone == "vda_wide":
        model.depthnet.enable_vda_wide()
    elif args.depth_backbone == "streamvggt":
        model.depthnet.enable_streamvggt(
            source_root=args.streamvggt_source,
            checkpoint=args.streamvggt_checkpoint,
            state_mode=args.streamvggt_state_mode,
            device=torch.device("cuda"),
        )
    elif args.depth_backbone == "cut3r":
        model.depthnet.enable_cut3r(
            source_root=args.cut3r_source,
            checkpoint=args.cut3r_checkpoint,
            state_mode=args.cut3r_state_mode,
            device=torch.device("cuda"),
        )
    if args.depth_backbone in ("vda_wide", "cut3r"):
        attachment_sha256 = module_state_sha256(model.depthnet.conv)
        (args.output_dir / "attachment_init_sha256.txt").write_text(
            attachment_sha256 + "\n"
        )
        print(f"attachment_init_sha256={attachment_sha256}", flush=True)
    parameters = trainable_parameters(
        model,
        args.adaptation_mode,
        args.vda_lora_rank,
        args.vda_lora_alpha,
    )
    model.upsampling_mode = args.upsampling_mode
    model.cuda().train()
    model.freeze_bn()
    model.depthnet.depthanything.eval()
    if args.depth_backbone in ("streamvggt", "cut3r"):
        optimizer_parameter_ids = {id(parameter) for parameter in parameters}
        external_parameters = (
            model.depthnet.streamvggt_parameters()
            if args.depth_backbone == "streamvggt"
            else model.depthnet.cut3r_parameters()
        )
        overlap = optimizer_parameter_ids.intersection(
            id(parameter) for parameter in external_parameters
        )
        if overlap:
            raise RuntimeError("External backbone parameters entered the optimizer")
        if any(
            "streamvggt" in key.lower() or "cut3r" in key.lower()
            for key in model.state_dict()
        ):
            raise RuntimeError("External backbone weights entered SAV state_dict")
        if args.depth_backbone == "streamvggt":
            retained_sav_sha256 = model_state_sha256(model)
            if retained_sav_sha256 != loaded_sav_sha256:
                raise RuntimeError(
                    "Attaching StreamVGGT changed retained SAV tensors"
                )
    task_direction = None
    if args.task_direction_base is not None:
        if args.adaptation_mode != "full_core":
            raise ValueError(
                "task-direction preservation requires full_core adaptation"
            )
        task_direction = build_task_direction(
            model,
            args.task_direction_base,
            args.task_direction_scope,
        )
    optimizer_parameters = parameters
    if args.correlation_evidence_lr is not None:
        evidence_parameter = (
            model.normalized_correlation_mix
            if args.normalized_correlation
            else model.raw_correlation_gain
        )
        optimizer_parameters = [
            {
                "params": [
                    parameter
                    for parameter in parameters
                    if parameter is not evidence_parameter
                ],
                "lr": args.lr,
            },
            {
                "params": [evidence_parameter],
                "lr": args.correlation_evidence_lr,
            },
        ]
    elif args.igev_geometry_lr is not None:
        evidence_parameters = list(
            model.igev_geometry_projection.parameters()
        )
        evidence_parameter_ids = {
            id(parameter) for parameter in evidence_parameters
        }
        optimizer_parameters = [
            {
                "params": [
                    parameter
                    for parameter in parameters
                    if id(parameter) not in evidence_parameter_ids
                ],
                "lr": args.lr,
            },
            {
                "params": evidence_parameters,
                "lr": args.igev_geometry_lr,
            },
        ]
    optimizer = torch.optim.AdamW(
        optimizer_parameters,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = None
    if args.one_cycle:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=args.lr,
            total_steps=args.steps,
            pct_start=0.01,
            cycle_momentum=False,
            anneal_strategy="linear",
        )
    scaler = torch.amp.GradScaler("cuda", enabled=args.mixed_precision)
    print(
        f"trainable_parameters={sum(parameter.numel() for parameter in parameters)} "
        f"clips={len(loader.dataset)} "
        f"sav_state_sha256={loaded_sav_sha256}"
    )

    # Keep data order and stochastic radiometric fields independent of optional
    # module initialization.
    seed_everything(args.seed)
    data_iterator = iter(loader)
    for step in range(1, args.steps + 1):
        step_started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        try:
            batch = next(data_iterator)
        except StopIteration:
            data_iterator = iter(loader)
            batch = next(data_iterator)
        optimizer.zero_grad(set_to_none=True)
        surface_strength = None
        if args.surface_radiance_strengths:
            surface_strength = args.surface_radiance_strengths[
                (step - 1) % len(args.surface_radiance_strengths)
            ]
        with torch.amp.autocast("cuda", enabled=args.mixed_precision):
            loss, epe, stats = batch_loss(
                model,
                teacher,
                motion_model,
                batch,
                args.train_iters,
                args.radiometric_aug_strength,
                args.trajectory_projection_weight,
                args.trajectory_low_modes,
                args.full_teacher_distill_weight,
                args.temporal_delta_weight,
                args.temporal_delta_mode,
                args.temporal_delta_trim_quantile,
                args.temporal_delta_tail_coupling,
                args.motion_aligned_temporal_weight,
                args.motion_flow_updates,
                args.motion_flow_control,
                args.motion_increment_target,
                args.privileged_transport_distillation,
                args.material_radiance_commutation,
                args.temporal_aux_scope,
                args.disparity_tail_weight,
                args.range_aux_scope,
                args.photometric_hard_weight,
                args.surface_gradient_weight,
                args.surface_gradient_mode,
                args.surface_gradient_scales,
                args.surface_curvature_weight,
                args.surface_aux_scope,
                surface_strength,
                args.surface_radiance_mode,
                args.seed * 100000 + step,
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        scaler.step(optimizer)
        scaler.update()
        task_coefficient_before = None
        task_coefficient_after = None
        if task_direction is not None:
            (
                task_coefficient_before,
                task_coefficient_after,
            ) = project_task_direction(
                task_direction,
                args.task_direction_constraint,
            )
        if scheduler is not None and step < args.steps:
            scheduler.step()
        print(
            json.dumps(
                {
                    "step": step,
                    "loss": float(loss.detach()),
                    "train_epe": epe,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "step_seconds": time.perf_counter() - step_started,
                    "peak_memory_gib": (
                        torch.cuda.max_memory_allocated() / 2**30
                    ),
                    "surface_radiance_strength": surface_strength,
                    "task_direction_coefficient_before": (
                        task_coefficient_before
                    ),
                    "task_direction_coefficient_after": (
                        task_coefficient_after
                    ),
                    **stats,
                }
            ),
            flush=True,
        )
        if step % args.save_every == 0 or step == args.steps:
            save_checkpoint(model, optimizer, step, args.output_dir)


if __name__ == "__main__":
    main()
