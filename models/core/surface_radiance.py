"""Surface-coupled radiance environments for stereo training."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def forward_warp_surface_field(
    field: torch.Tensor,
    disparity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward-warp a left-chart field to the right view with a z-buffer.

    Args:
        field: ``N x C x H x W`` values defined on the left surface chart.
        disparity: ``N x H x W`` positive left-view disparity.

    Returns:
        Warped field and a ``N x 1 x H x W`` visibility mask. Collisions keep
        the source with the largest disparity (the frontmost surface).
    """
    if field.ndim != 4 or disparity.ndim != 3:
        raise ValueError("field must be NCHW and disparity must be NHW")
    if field.shape[0] != disparity.shape[0] or field.shape[-2:] != disparity.shape[-2:]:
        raise ValueError("field and disparity shapes do not agree")

    batch, channels, height, width = field.shape
    x = torch.arange(width, device=field.device).view(1, 1, width)
    y = torch.arange(height, device=field.device).view(1, height, 1)
    right_x = torch.round(x - disparity).long()
    valid = torch.isfinite(disparity) & (disparity >= 0)
    valid &= (right_x >= 0) & (right_x < width)
    target = (y * width + right_x.clamp(0, width - 1)).flatten(1)

    output = field.new_zeros(batch, channels, height * width)
    visibility = torch.zeros(
        batch,
        height * width,
        dtype=torch.bool,
        device=field.device,
    )
    flat_field = field.flatten(2)
    flat_disparity = disparity.flatten(1)
    flat_valid = valid.flatten(1)

    for index in range(batch):
        targets = target[index, flat_valid[index]]
        depths = flat_disparity[index, flat_valid[index]]
        best = flat_disparity.new_full((height * width,), -torch.inf)
        best.scatter_reduce_(0, targets, depths, reduce="amax", include_self=True)
        winner = torch.isclose(depths, best[targets], rtol=0, atol=1e-6)
        winner_targets = targets[winner]
        winner_values = flat_field[index, :, flat_valid[index]][:, winner]
        counts = flat_disparity.new_zeros(height * width)
        counts.scatter_add_(
            0,
            winner_targets,
            torch.ones_like(winner_targets, dtype=counts.dtype),
        )
        output[index].scatter_add_(
            1,
            winner_targets.unsqueeze(0).expand(channels, -1),
            winner_values,
        )
        nonzero = counts > 0
        output[index, :, nonzero] /= counts[nonzero]
        visibility[index] = nonzero

    return (
        output.view(batch, channels, height, width),
        visibility.view(batch, 1, height, width),
    )


def _ar1_field(
    batch: int,
    frames: int,
    height: int,
    width: int,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
    rho: float,
) -> torch.Tensor:
    knots = []
    state = torch.randn(
        batch,
        1,
        4,
        6,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    innovation_scale = math.sqrt(1.0 - rho * rho)
    for _ in range(frames):
        innovation = torch.randn(
            state.shape,
            generator=generator,
            device=device,
            dtype=dtype,
        )
        state = rho * state + innovation_scale * innovation
        knots.append(state)
    field = torch.stack(knots, dim=1).flatten(0, 1)
    field = F.interpolate(
        field,
        size=(height, width),
        mode="bicubic",
        align_corners=False,
    )
    return torch.tanh(field).unflatten(0, (batch, frames))


def surface_coupled_radiance(
    images: torch.Tensor,
    disparity: torch.Tensor,
    strength: float,
    seed: int,
    rho: float = 0.95,
    mode: str = "full",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply a reproducible, temporally coherent stereo-radiance environment.

    This pilot family is deliberately analytic. Shared and view-specific
    fields are defined on the left surface chart; right-view fields are
    transported with disparity before being applied.
    """
    if images.ndim != 6 or images.shape[2:4] != (2, 3):
        raise ValueError("images must have shape B,T,2,3,H,W")
    if disparity.ndim != 4:
        raise ValueError("disparity must have shape B,T,H,W")
    if images.shape[:2] != disparity.shape[:2] or images.shape[-2:] != disparity.shape[-2:]:
        raise ValueError("images and disparity shapes do not agree")
    if strength < 0:
        raise ValueError("strength must be non-negative")
    if mode not in {"full", "shared", "shuffled"}:
        raise ValueError(f"unknown radiance mode: {mode}")

    batch, frames, _, _, height, width = images.shape
    generator = torch.Generator(device=images.device)
    generator.manual_seed(seed)
    fields = [
        _ar1_field(
            batch,
            frames,
            height,
            width,
            generator,
            images.device,
            images.dtype,
            rho,
        )
        for _ in range(4)
    ]
    shared, left_specific, right_specific, highlight_base = fields
    left_highlight = torch.sigmoid(8.0 * (highlight_base - 0.55))
    if mode == "shared":
        right_specific = torch.zeros_like(right_specific)
        right_highlight = left_highlight
    else:
        right_highlight = torch.sigmoid(
            8.0 * (0.8 * highlight_base + 0.2 * right_specific - 0.55)
        )

    right_sources = torch.cat([shared, right_specific, right_highlight], dim=2)
    if mode == "shuffled":
        right_sources = torch.roll(right_sources, shifts=width // 3, dims=-1)
    right_chart, right_visible = forward_warp_surface_field(
        right_sources.flatten(0, 1),
        disparity.flatten(0, 1),
    )
    right_chart = right_chart.unflatten(0, (batch, frames))
    right_visible = right_visible.unflatten(0, (batch, frames))
    right_shared, right_specific_warped, right_highlight_warped = right_chart.split(1, dim=2)

    normalized = images / 255.0
    output = normalized.clone()
    if mode == "shared":
        left_specific = torch.zeros_like(left_specific)
    left_log_gain = strength * (shared + 0.5 * left_specific)
    right_log_gain = strength * (right_shared + 0.5 * right_specific_warped)
    output[:, :, 0] = (
        normalized[:, :, 0] * torch.exp(left_log_gain)
        + 0.25 * strength * left_highlight
    ).clamp(0, 1)
    rendered_right = (
        normalized[:, :, 1] * torch.exp(right_log_gain)
        + 0.25 * strength * right_highlight_warped
    ).clamp(0, 1)
    output[:, :, 1] = torch.where(
        right_visible,
        rendered_right,
        normalized[:, :, 1],
    )
    return output * 255.0, right_visible[:, :, 0]
