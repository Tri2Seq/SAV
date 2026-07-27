"""Material-point counterfactual radiance rendering."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from stereoanyvideo.models.core.surface_radiance import (
    forward_warp_surface_field,
)


def sampling_grid(
    horizontal: torch.Tensor,
    vertical: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, height, width = horizontal.shape
    valid = (
        (horizontal >= 0)
        & (horizontal <= width - 1)
        & (vertical >= 0)
        & (vertical <= height - 1)
    )
    grid = torch.stack(
        (
            2.0 * horizontal / max(width - 1, 1) - 1.0,
            2.0 * vertical / max(height - 1, 1) - 1.0,
        ),
        dim=-1,
    )
    return grid, valid


def sample_right_at_disparity(
    right: torch.Tensor,
    disparity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a right image on the corresponding left-view surface chart."""
    batch, _, height, width = right.shape
    yy, xx = torch.meshgrid(
        torch.arange(height, device=right.device, dtype=right.dtype),
        torch.arange(width, device=right.device, dtype=right.dtype),
        indexing="ij",
    )
    horizontal = xx[None] - disparity
    vertical = yy[None].expand(batch, -1, -1)
    grid, valid = sampling_grid(horizontal, vertical)
    sampled = F.grid_sample(
        right,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return sampled, valid


def warp_field(
    field: torch.Tensor,
    target_to_source_flow: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Warp a source-chart field onto a target chart."""
    batch, _, height, width = field.shape
    yy, xx = torch.meshgrid(
        torch.arange(height, device=field.device, dtype=field.dtype),
        torch.arange(width, device=field.device, dtype=field.dtype),
        indexing="ij",
    )
    horizontal = xx[None] + target_to_source_flow[:, 0]
    vertical = yy[None] + target_to_source_flow[:, 1]
    grid, valid = sampling_grid(horizontal, vertical)
    warped = F.grid_sample(
        field,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return warped, valid


def cross_view_log_residual(
    left: torch.Tensor,
    right: torch.Tensor,
    disparity: torch.Tensor,
    epsilon: float = 1.0 / 255.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-channel right-minus-left log radiance at GT matches."""
    matched_right, in_bounds = sample_right_at_disparity(right, disparity)
    residual = (
        torch.log(matched_right.clamp_min(epsilon))
        - torch.log(left.clamp_min(epsilon))
    )
    valid = (
        in_bounds
        & torch.isfinite(disparity)
        & (disparity > 0)
        & torch.isfinite(residual).all(dim=1)
    )
    return residual, valid


def material_radiance_counterfactual(
    target_left: torch.Tensor,
    target_right: torch.Tensor,
    source_left: torch.Tensor,
    source_right: torch.Tensor,
    target_disparity: torch.Tensor,
    source_disparity: torch.Tensor,
    target_valid: torch.Tensor,
    source_valid: torch.Tensor,
    target_to_source_flow: torch.Tensor,
    source_to_target_flow: torch.Tensor,
    shuffled: bool = False,
    cycle_threshold: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Move a measured cross-view radiance residual along a material track."""
    if target_left.shape != target_right.shape:
        raise ValueError("Target left/right image shapes differ")
    if source_left.shape != source_right.shape:
        raise ValueError("Source left/right image shapes differ")
    target_residual, target_match_valid = cross_view_log_residual(
        target_left, target_right, target_disparity
    )
    source_residual, source_match_valid = cross_view_log_residual(
        source_left, source_right, source_disparity
    )
    source_support = source_match_valid & source_valid.bool()
    warped_source_weight, flow_valid = warp_field(
        source_support[:, None].to(source_residual.dtype),
        target_to_source_flow,
    )
    warped_source_residual, _ = warp_field(
        source_residual * source_support[:, None],
        target_to_source_flow,
    )
    warped_source_residual = (
        warped_source_residual
        / warped_source_weight.clamp_min(1e-6)
    )
    warped_reverse, reverse_valid = warp_field(
        source_to_target_flow, target_to_source_flow
    )
    cycle_error = torch.linalg.vector_norm(
        target_to_source_flow + warped_reverse, dim=1
    )
    precycle_support = (
        target_valid.bool()
        & target_match_valid
        & flow_valid
        & reverse_valid
        & (warped_source_weight[:, 0] > 0)
    )
    support = precycle_support & (cycle_error <= cycle_threshold)

    transported_residual = warped_source_residual
    if shuffled:
        transported_residual = transported_residual.clone()
        for batch_index in range(len(transported_residual)):
            values = transported_residual[batch_index, :, support[batch_index]]
            transported_residual[batch_index, :, support[batch_index]] = (
                torch.roll(values, shifts=values.shape[-1] // 2, dims=-1)
            )

    desired_right_chart = torch.exp(
        torch.log(target_left.clamp_min(1.0 / 255.0))
        + transported_residual
    )
    rendered_right, visible = forward_warp_surface_field(
        desired_right_chart,
        target_disparity,
    )
    rendered_support, support_visible = forward_warp_surface_field(
        support[:, None].to(target_left.dtype),
        target_disparity,
    )
    right_support = visible & support_visible & (rendered_support > 0.999)
    counterfactual_right = torch.where(
        right_support,
        rendered_right.clamp(0, 1),
        target_right,
    )
    return counterfactual_right, {
        "left_support": support,
        "right_support": right_support[:, 0],
        "target_residual": target_residual,
        "target_match_valid": target_match_valid,
        "transported_residual": transported_residual,
        "cycle_error": cycle_error,
        "precycle_support": precycle_support,
        "unclipped_right": rendered_right,
    }
