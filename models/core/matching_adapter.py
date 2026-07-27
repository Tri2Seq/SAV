"""Minimal matching-feature interface for candidate-order adaptation."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class LinearMatchingAdapter(nn.Module):
    """Zero-initialized low-rank linear residual on matching features."""

    def __init__(self, channels: int = 128, rank: int = 8) -> None:
        super().__init__()
        if channels <= 0 or rank <= 0:
            raise ValueError("channels and rank must be positive")
        self.channels = channels
        self.rank = rank
        self.down = nn.Conv2d(channels, rank, kernel_size=1, bias=False)
        self.up = nn.Conv2d(rank, channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features + self.up(self.down(features))

    def materialized_weight(self) -> torch.Tensor:
        """Return the equivalent channels-by-channels 1x1 projection."""
        down = self.down.weight[:, :, 0, 0]
        up = self.up.weight[:, :, 0, 0]
        identity = torch.eye(
            self.channels,
            device=down.device,
            dtype=down.dtype,
        )
        return (identity + up @ down)[:, :, None, None]


def center_candidate_evidence(
    correlation: torch.Tensor,
    groups: int = 4,
    patch_width: int = 9,
) -> torch.Tensor:
    """Read the a=0 candidate similarities from a wide AAPC tensor.

    A wide AAPC group stores all ordered (left_offset, right_offset)
    pairs in row-major order. The center left-offset row therefore starts
    at ``(patch_width // 2) * patch_width``.
    """
    channels_per_group = patch_width * patch_width
    expected_channels = groups * channels_per_group
    if correlation.ndim != 4:
        raise ValueError("correlation must have shape NCHW")
    if correlation.shape[1] != expected_channels:
        raise ValueError(
            f"expected {expected_channels} channels, "
            f"got {correlation.shape[1]}"
        )
    grouped = correlation.unflatten(1, (groups, channels_per_group))
    start = (patch_width // 2) * patch_width
    return grouped[:, :, start : start + patch_width].mean(dim=1)
