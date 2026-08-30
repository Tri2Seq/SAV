"""DSCF, MSSA, and probability-volume components from the S3L paper."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torchvision.ops import DeformConv2d
except (ImportError, RuntimeError):  # pragma: no cover - fallback for CPU-only installs
    DeformConv2d = None


class ConvNormAct(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, dim: int = 2):
        padding = kernel_size // 2
        conv = nn.Conv3d if dim == 3 else nn.Conv2d
        norm = nn.GroupNorm(min(8, out_channels), out_channels)
        super().__init__(conv(in_channels, out_channels, kernel_size, padding=padding, bias=False), norm, nn.ELU(inplace=True))


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.ReLU(inplace=True), nn.Conv2d(hidden, channels, 1))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        avg = self.mlp(F.adaptive_avg_pool2d(value, 1))
        maximum = self.mlp(F.adaptive_max_pool2d(value, 1))
        return value * torch.sigmoid(avg + maximum)


class SpatialAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        pooled = torch.cat((value.mean(1, keepdim=True), value.amax(1, keepdim=True)), dim=1)
        return torch.sigmoid(self.conv(pooled))


class DeformableAlign(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.offset = nn.Conv2d(2 * channels, 18, 3, padding=1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        if DeformConv2d is None:
            self.deform = None
            self.fallback = nn.Conv2d(channels, channels, 3, padding=1)
        else:
            self.deform = DeformConv2d(channels, channels, 3, padding=1, bias=False)
            self.fallback = None

    def forward(self, reference: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        offsets = self.offset(torch.cat((reference, source), dim=1))
        if self.deform is None:
            return self.fallback(source)
        return self.deform(source, offsets)


def _shift_left(value: torch.Tensor, disparity: int) -> torch.Tensor:
    if disparity == 0:
        return value
    if disparity >= value.shape[-1]:
        return torch.zeros_like(value)
    return F.pad(value[..., :-disparity], (disparity, 0))


def groupwise_correlation_volume(left: torch.Tensor, right: torch.Tensor, disparities: int, groups: int) -> torch.Tensor:
    if left.shape != right.shape:
        raise ValueError("Stereo features must have identical shapes")
    batch, channels, height, width = left.shape
    if channels % groups:
        raise ValueError(f"{channels} channels are not divisible by {groups} groups")
    group_channels = channels // groups
    left_grouped = left.reshape(batch, groups, group_channels, height, width)
    windows = F.pad(right, (disparities - 1, 0)).unfold(-1, disparities, 1)
    windows = windows.flip(-1).permute(0, 1, 4, 2, 3)
    windows = windows.reshape(batch, groups, group_channels, disparities, height, width)
    return torch.einsum("bgchw,bgcdhw->bgdhw", left_grouped, windows) / group_channels


def normalized_temporal_volume(current: torch.Tensor, previous: torch.Tensor, disparities: int) -> torch.Tensor:
    current = F.normalize(current, dim=1, eps=1e-6)
    previous = F.normalize(previous, dim=1, eps=1e-6)
    windows = F.pad(previous, (disparities - 1, 0)).unfold(-1, disparities, 1)
    windows = windows.flip(-1).permute(0, 1, 4, 2, 3)
    return torch.einsum("bchw,bcdhw->bdhw", current, windows).unsqueeze(1)


class CoupledCostFusion(nn.Module):
    """Progressive temporal-to-stereo residual coupling from Eq. (7)."""

    def __init__(self, groups: int) -> None:
        super().__init__()
        self.f2 = ConvNormAct(groups, groups, 3, dim=3)
        self.f1 = ConvNormAct(groups, groups, 3, dim=3)

    def forward(self, stereo: torch.Tensor, temporal: torch.Tensor) -> torch.Tensor:
        if temporal.shape[1] == 1:
            temporal = temporal.expand(-1, stereo.shape[1], -1, -1, -1)
        if stereo.shape != temporal.shape:
            raise ValueError(f"Cost-volume mismatch: {stereo.shape} versus {temporal.shape}")
        return self.f1(self.f2(stereo + temporal)) + stereo


@dataclass
class DSCFOutput:
    features: torch.Tensor
    stereo_cost: torch.Tensor
    temporal_cost: torch.Tensor
    fused_cost: torch.Tensor
    spatial_attention: torch.Tensor


class DSCF(nn.Module):
    """Deformable Spatiotemporal Cross-View Fusion."""

    def __init__(self, channels: int, groups: int = 8, disparities: int = 41) -> None:
        super().__init__()
        self.disparities = disparities
        self.groups = groups
        self.channel_attention = nn.ModuleList(ChannelAttention(channels) for _ in range(4))
        self.spatial_attention = SpatialAttention()
        self.align = nn.ModuleList(DeformableAlign(channels) for _ in range(3))
        self.coupling = CoupledCostFusion(groups)
        self.cost_projection = ConvNormAct(groups, groups, 3, dim=3)
        self.cost_to_feature = nn.Conv2d(groups, channels, 1)
        self.output = nn.Sequential(ConvNormAct(2 * channels, channels), ChannelAttention(channels))

    def forward(
        self,
        current_left: torch.Tensor,
        current_right: torch.Tensor,
        previous_mid: torch.Tensor,
        previous_coarse: torch.Tensor,
        temporal_enabled: bool = True,
        stereo_enabled: bool = True,
    ) -> DSCFOutput:
        target_size = current_left.shape[-2:]
        groups = [current_left, current_right, previous_mid, previous_coarse]
        groups = [F.interpolate(value, target_size, mode="bilinear", align_corners=False) for value in groups]
        groups = [attention(value) for attention, value in zip(self.channel_attention, groups)]
        spatial_source = 0.5 * (groups[0] + groups[1]) if stereo_enabled else groups[0]
        spatial = self.spatial_attention(spatial_source)
        groups = [value * spatial for value in groups]
        reference = groups[0]
        if stereo_enabled:
            right = self.align[0](reference, groups[1])
            stereo_cost = groupwise_correlation_volume(reference, right, self.disparities, self.groups)
        else:
            stereo_cost = reference.new_zeros(
                reference.shape[0], self.groups, self.disparities,
                reference.shape[2], reference.shape[3],
            )
        if temporal_enabled:
            prev_mid = self.align[1](reference, groups[2])
            prev_coarse = self.align[2](reference, groups[3])
            previous = 0.5 * (prev_mid + prev_coarse)
            temporal_cost = normalized_temporal_volume(reference, previous, self.disparities)
        else:
            temporal_cost = stereo_cost.new_zeros(
                stereo_cost.shape[0], 1, stereo_cost.shape[2], stereo_cost.shape[3], stereo_cost.shape[4]
            )
        fused_cost = self.coupling(stereo_cost, temporal_cost)
        cost_feature = self.cost_to_feature(self.cost_projection(fused_cost).mean(dim=2))
        features = self.output(torch.cat((current_left, cost_feature), dim=1))
        return DSCFOutput(features, stereo_cost, temporal_cost, fused_cost, spatial)


class ConvGRUCell(nn.Module):
    def __init__(self, input_channels: int, hidden_channels: int, kernel_size: int) -> None:
        super().__init__()
        padding = kernel_size // 2
        merged = input_channels + hidden_channels
        self.gates = nn.Conv2d(merged, 2 * hidden_channels, kernel_size, padding=padding)
        self.candidate = nn.Conv2d(merged, hidden_channels, kernel_size, padding=padding)

    def forward(self, value: torch.Tensor, hidden: torch.Tensor | None) -> torch.Tensor:
        if hidden is None:
            hidden = value.new_zeros(value.shape[0], self.candidate.out_channels, *value.shape[-2:])
        z, r = torch.sigmoid(self.gates(torch.cat((hidden, value), dim=1))).chunk(2, dim=1)
        candidate = torch.tanh(self.candidate(torch.cat((r * hidden, value), dim=1)))
        return (1.0 - z) * hidden + z * candidate


@dataclass
class MSSAOutput:
    features: torch.Tensor
    hidden: torch.Tensor
    small_hidden: torch.Tensor
    large_hidden: torch.Tensor


class MSSA(nn.Module):
    """Multi-Scale Selective Spatiotemporal Aggregation."""

    def __init__(self, channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.input_projection = ConvNormAct(4 * channels, hidden_channels)
        self.small_gru = ConvGRUCell(hidden_channels, hidden_channels, 3)
        self.large_gru = ConvGRUCell(hidden_channels, hidden_channels, 7)
        self.fuse = ConvNormAct(2 * hidden_channels, channels)

    def forward(
        self,
        decoder_features: torch.Tensor,
        current_encoder: torch.Tensor,
        previous_mid: torch.Tensor,
        previous_coarse: torch.Tensor,
        previous_hidden: torch.Tensor | None,
        spatial_attention: torch.Tensor,
        adjacent_hidden: torch.Tensor | None = None,
        temporal_enabled: bool = True,
    ) -> MSSAOutput:
        if not temporal_enabled:
            hidden = decoder_features.new_zeros(
                decoder_features.shape[0], self.small_gru.candidate.out_channels, *decoder_features.shape[-2:]
            )
            return MSSAOutput(decoder_features, hidden, hidden, hidden)
        size = decoder_features.shape[-2:]
        values = [current_encoder, previous_mid, previous_coarse]
        values = [F.interpolate(value, size, mode="bilinear", align_corners=False) for value in values]
        merged = self.input_projection(torch.cat((decoder_features, *values), dim=1))
        if adjacent_hidden is not None:
            adjacent_hidden = F.interpolate(adjacent_hidden, size, mode="bilinear", align_corners=False)
            previous_hidden = adjacent_hidden if previous_hidden is None else 0.5 * (previous_hidden + adjacent_hidden)
        small = self.small_gru(merged, previous_hidden)
        large = self.large_gru(merged, previous_hidden)
        attention = F.interpolate(spatial_attention, size, mode="bilinear", align_corners=False)
        small_selected = small * attention
        large_selected = large * (1.0 - attention)
        hidden = small_selected + large_selected
        features = decoder_features + self.fuse(torch.cat((small_selected, large_selected), dim=1))
        return MSSAOutput(features, hidden, small, large)


class DisparityDistribution(nn.Module):
    """Convert 49-way inverse-depth logits to disparity and metric depth."""

    def __init__(self, minimum: float = 2.0, maximum: float = 164.0, levels: int = 49) -> None:
        super().__init__()
        if minimum <= 0 or maximum <= minimum or levels < 2:
            raise ValueError("Disparity support requires 0 < minimum < maximum and at least two levels")
        endpoints = torch.tensor((minimum, maximum), dtype=torch.float32).log()
        bins = torch.linspace(endpoints[0], endpoints[1], levels).exp()
        self.register_buffer("bins", bins.reshape(1, levels, 1, 1), persistent=True)

    def forward(self, logits: torch.Tensor, focal_baseline: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        probability = torch.softmax(logits, dim=1)
        disparity = (probability * self.bins.to(logits)).sum(dim=1, keepdim=True)
        while focal_baseline.ndim < disparity.ndim:
            focal_baseline = focal_baseline.unsqueeze(-1)
        depth = focal_baseline / disparity.clamp_min(1e-6)
        return probability, disparity, depth
