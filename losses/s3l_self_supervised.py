"""Three-stage self-supervised losses for the S3L reproduction."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.s3l.geometry import warp_source_to_target
from models.s3l.model import S3LModelOutput


class SSIM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.pad = nn.ReflectionPad2d(1)
        self.pool = nn.AvgPool2d(3, 1)

    def forward(self, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        first, second = self.pad(first), self.pad(second)
        mu_first, mu_second = self.pool(first), self.pool(second)
        sigma_first = self.pool(first * first) - mu_first * mu_first
        sigma_second = self.pool(second * second) - mu_second * mu_second
        sigma_cross = self.pool(first * second) - mu_first * mu_second
        numerator = (2 * mu_first * mu_second + 0.01**2) * (2 * sigma_cross + 0.03**2)
        denominator = (mu_first.square() + mu_second.square() + 0.01**2) * (sigma_first + sigma_second + 0.03**2)
        return torch.clamp((1.0 - numerator / denominator.clamp_min(1e-7)) / 2.0, 0.0, 1.0)


def photometric_error(target: torch.Tensor, reconstruction: torch.Tensor, ssim: SSIM, alpha: float = 0.85) -> torch.Tensor:
    l1 = (target - reconstruction).abs().mean(dim=1, keepdim=True)
    structural = ssim(target, reconstruction).mean(dim=1, keepdim=True)
    return alpha * structural + (1.0 - alpha) * l1


def warp_right_to_left(right: torch.Tensor, disparity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    batch, _, height, width = right.shape
    ys, xs = torch.meshgrid(
        torch.arange(height, device=right.device, dtype=right.dtype),
        torch.arange(width, device=right.device, dtype=right.dtype),
        indexing="ij",
    )
    source_x = xs[None] - disparity[:, 0]
    grid_x = 2.0 * source_x / max(width - 1, 1) - 1.0
    grid_y = 2.0 * ys[None] / max(height - 1, 1) - 1.0
    grid = torch.stack((grid_x, grid_y.expand_as(grid_x)), dim=-1)
    valid = ((source_x >= 0) & (source_x <= width - 1)).unsqueeze(1)
    reconstruction = F.grid_sample(right, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return reconstruction, valid.to(right.dtype)


def discrete_stereo_reconstruction(
    right: torch.Tensor,
    probability: torch.Tensor,
    disparity_bins: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct the left view by marginalizing all disparity hypotheses."""
    if probability.shape[1] != disparity_bins.numel():
        raise ValueError("Probability volume and disparity support disagree")
    reconstruction = torch.zeros_like(right)
    support = torch.zeros_like(probability[:, :1])
    for index, disparity in enumerate(disparity_bins):
        plane = torch.full_like(probability[:, :1], disparity)
        warped, valid = warp_right_to_left(right, plane)
        weight = probability[:, index : index + 1]
        reconstruction = reconstruction + weight * warped
        support = support + weight * valid
    return reconstruction, support


def edge_aware_smoothness(disparity: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    normalized = disparity / disparity.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    dx_disp = (normalized[..., :, 1:] - normalized[..., :, :-1]).abs()
    dy_disp = (normalized[..., 1:, :] - normalized[..., :-1, :]).abs()
    dx_image = (image[..., :, 1:] - image[..., :, :-1]).abs().mean(dim=1, keepdim=True)
    dy_image = (image[..., 1:, :] - image[..., :-1, :]).abs().mean(dim=1, keepdim=True)
    return (dx_disp * torch.exp(-dx_image)).mean() + (dy_disp * torch.exp(-dy_image)).mean()


def spatial_gradient(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return value[..., :, 1:] - value[..., :, :-1], value[..., 1:, :] - value[..., :-1, :]


def half_object_edge_mask(disparity: torch.Tensor, threshold: float = 0.13) -> torch.Tensor:
    """Create the TiO/S3L half-object-edge teacher selection map."""
    normalized = disparity / disparity.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    dx, dy = spatial_gradient(normalized)
    edge = F.pad(dx.abs(), (0, 1, 0, 0)) + F.pad(dy.abs(), (0, 0, 0, 1))
    edge = F.max_pool2d(edge, 3, stride=1, padding=1)
    return (edge > threshold).to(disparity.dtype)


@dataclass(frozen=True)
class S3LLossWeights:
    stereo_smoothness: float = 0.0008
    temporal_smoothness: float = 0.008
    temporal_consistency: float = 0.01
    stereo_guidance: float = 0.01
    monocular_distillation: float = 0.01


class S3LSelfSupervisedLoss(nn.Module):
    def __init__(
        self,
        weights: S3LLossWeights = S3LLossWeights(),
        photometric_ssim_weight: float = 0.85,
        distillation_temperature: float = 1.0,
        half_edge_threshold: float = 0.13,
        disparity_min: float = 2.0,
        disparity_max: float = 164.0,
        disparity_levels: int = 49,
    ) -> None:
        super().__init__()
        self.weights = weights
        self.photometric_ssim_weight = photometric_ssim_weight
        self.temperature = distillation_temperature
        self.half_edge_threshold = half_edge_threshold
        self.ssim = SSIM()
        endpoints = torch.tensor((disparity_min, disparity_max), dtype=torch.float32).log()
        disparity_bins = torch.linspace(endpoints[0], endpoints[1], disparity_levels).exp()
        self.register_buffer("disparity_bins", disparity_bins, persistent=True)

    def stereo_stage(self, output: S3LModelOutput, left: torch.Tensor, right: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        disparity = output.stereo_disparity.flatten(0, 1)
        left_flat, right_flat = left.flatten(0, 1), right.flatten(0, 1)
        reconstruction, valid = warp_right_to_left(right_flat, disparity)
        stereo_reconstruction = (photometric_error(left_flat, reconstruction, self.ssim, self.photometric_ssim_weight) * valid).sum() / valid.sum().clamp_min(1.0)
        stereo_smoothness = edge_aware_smoothness(disparity, left_flat)
        total = stereo_reconstruction + self.weights.stereo_smoothness * stereo_smoothness
        return total, {"stereo_reconstruction": stereo_reconstruction, "stereo_smoothness": stereo_smoothness}

    def temporal_stage(
        self,
        output: S3LModelOutput,
        left: torch.Tensor,
        intrinsics: torch.Tensor,
        stereo_teacher: S3LModelOutput,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        losses = []
        consistency_terms = []
        guidance_terms = []
        smoothness_terms = []
        for index in range(1, left.shape[1]):
            previous_image = left[:, index - 1]
            current_image = left[:, index]
            current_depth = output.stereo_depth[:, index]
            previous_depth = output.stereo_depth[:, index - 1]
            transform = output.source_from_target[:, index]
            reconstructed, valid = warp_source_to_target(previous_image, current_depth, intrinsics, transform)
            temporal_reconstruction = (photometric_error(current_image, reconstructed, self.ssim, self.photometric_ssim_weight) * valid).sum() / valid.sum().clamp_min(1.0)
            warped_depth, depth_valid = warp_source_to_target(previous_depth, current_depth, intrinsics, transform)
            temporal_consistency = ((current_depth - warped_depth).abs() * depth_valid).sum() / depth_valid.sum().clamp_min(1.0)
            temporal_smoothness = edge_aware_smoothness(current_depth, current_image)

            temporal_depth = current_depth
            stereo_depth = stereo_teacher.stereo_depth[:, index].detach()
            dx_mono, dy_mono = spatial_gradient(temporal_depth)
            dx_stereo, dy_stereo = spatial_gradient(stereo_depth)
            gradient = (dx_mono - dx_stereo).abs().mean() + (dy_mono - dy_stereo).abs().mean()
            stereo_guidance = gradient + (temporal_depth - stereo_depth).abs().mean()
            losses.append(temporal_reconstruction)
            consistency_terms.append(temporal_consistency)
            guidance_terms.append(stereo_guidance)
            smoothness_terms.append(temporal_smoothness)
        if not losses:
            zero = left.sum() * 0.0
            return zero, {name: zero for name in ("temporal_reconstruction", "temporal_consistency", "temporal_smoothness", "stereo_guidance")}
        reconstruction = torch.stack(losses).mean()
        consistency = torch.stack(consistency_terms).mean()
        guidance = torch.stack(guidance_terms).mean()
        smoothness = torch.stack(smoothness_terms).mean()
        total = reconstruction + self.weights.temporal_smoothness * smoothness + self.weights.temporal_consistency * consistency + self.weights.stereo_guidance * guidance
        return total, {
            "temporal_reconstruction": reconstruction,
            "temporal_consistency": consistency,
            "temporal_smoothness": smoothness,
            "stereo_guidance": guidance,
        }

    def distillation_stage(
        self,
        output: S3LModelOutput,
        stereo_teacher: S3LModelOutput,
        temporal_teacher: S3LModelOutput,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        edge = half_object_edge_mask(
            stereo_teacher.stereo_disparity.detach().flatten(0, 1), self.half_edge_threshold
        )
        edge = edge.unflatten(0, output.stereo_disparity.shape[:2])
        stereo_probability = stereo_teacher.stereo_probability.detach()
        temporal_probability = temporal_teacher.stereo_probability.detach()
        hybrid = (1.0 - edge) * stereo_probability + edge * temporal_probability
        student_log = F.log_softmax(output.mono_logits / self.temperature, dim=2)
        teacher_distribution = (hybrid / self.temperature).clamp_min(1e-8)
        teacher_distribution = teacher_distribution / teacher_distribution.sum(dim=2, keepdim=True)
        kl = F.kl_div(
            student_log, teacher_distribution, reduction="none"
        ).sum(dim=2).mean() * self.temperature**2
        hybrid_depth = (
            (1.0 - edge) * stereo_teacher.stereo_depth.detach()
            + edge * temporal_teacher.stereo_depth.detach()
        )
        depth_mse = F.mse_loss(output.mono_depth, hybrid_depth)
        total = kl + self.weights.monocular_distillation * depth_mse
        return total, {"monocular_kl": kl, "monocular_depth_mse": depth_mse}

    def forward(
        self,
        output: S3LModelOutput,
        left: torch.Tensor,
        right: torch.Tensor,
        intrinsics: torch.Tensor,
        epoch: int,
        stereo_teacher: S3LModelOutput | None = None,
        temporal_teacher: S3LModelOutput | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if epoch < 20:
            total, terms = self.stereo_stage(output, left, right)
            stage = 1
        elif epoch < 30:
            if stereo_teacher is None:
                raise ValueError("Stage 2 requires the frozen epoch-19 stereo teacher")
            total, terms = self.temporal_stage(output, left, intrinsics, stereo_teacher)
            stage = 2
        else:
            if stereo_teacher is None or temporal_teacher is None:
                raise ValueError("Stage 3 requires frozen epoch-19 stereo and epoch-29 temporal teachers")
            total, terms = self.distillation_stage(output, stereo_teacher, temporal_teacher)
            stage = 3
        terms["total"] = total
        terms["stage"] = torch.tensor(float(stage), device=total.device)
        return total, terms
