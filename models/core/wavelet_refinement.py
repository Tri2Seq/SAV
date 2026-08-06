"""Wavelet disparity refinement adapted from RRESM (MIT, Yang Ding, 2025)."""

from functools import partial

import pywt
import torch
import torch.nn.functional as F
from torch import nn


def _wavelet_filters(wave: str, channels: int) -> tuple[torch.Tensor, torch.Tensor]:
    basis = pywt.Wavelet(wave)
    dec_hi = torch.tensor(basis.dec_hi[::-1])
    dec_lo = torch.tensor(basis.dec_lo[::-1])
    dec = torch.stack(
        [
            dec_lo[:, None] * dec_lo[None],
            dec_lo[:, None] * dec_hi[None],
            dec_hi[:, None] * dec_lo[None],
            dec_hi[:, None] * dec_hi[None],
        ]
    )[:, None].repeat(channels, 1, 1, 1)
    rec_hi = torch.tensor(basis.rec_hi[::-1]).flip(0)
    rec_lo = torch.tensor(basis.rec_lo[::-1]).flip(0)
    rec = torch.stack(
        [
            rec_lo[:, None] * rec_lo[None],
            rec_lo[:, None] * rec_hi[None],
            rec_hi[:, None] * rec_lo[None],
            rec_hi[:, None] * rec_hi[None],
        ]
    )[:, None].repeat(channels, 1, 1, 1)
    return dec, rec


def _wavelet_transform(x: torch.Tensor, filters: torch.Tensor) -> torch.Tensor:
    batch, channels, height, width = x.shape
    padding = (filters.shape[2] // 2 - 1, filters.shape[3] // 2 - 1)
    x = F.conv2d(x, filters, stride=2, groups=channels, padding=padding)
    return x.reshape(batch, channels, 4, height // 2, width // 2)


def _inverse_wavelet_transform(
    x: torch.Tensor, filters: torch.Tensor
) -> torch.Tensor:
    batch, channels, _, height, width = x.shape
    padding = (filters.shape[2] // 2 - 1, filters.shape[3] // 2 - 1)
    x = x.reshape(batch, channels * 4, height, width)
    return F.conv_transpose2d(
        x, filters, stride=2, groups=channels, padding=padding
    )


class _ScaleModule(nn.Module):
    def __init__(self, dims: list[int], init_scale: float = 1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(*dims) * init_scale)
        self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x


class WTConv2d(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        levels: int = 1,
        wave: str = "db1",
        low_frequency_decay: float = 0.3,
    ):
        super().__init__()
        self.wt_levels = levels
        self.low_freq_decay = low_frequency_decay
        analysis, synthesis = _wavelet_filters(wave, channels)
        self.wt_filter = nn.Parameter(analysis, requires_grad=False)
        self.iwt_filter = nn.Parameter(synthesis, requires_grad=False)
        self.wt_function = partial(_wavelet_transform, filters=self.wt_filter)
        self.iwt_function = partial(
            _inverse_wavelet_transform, filters=self.iwt_filter
        )
        self.base_conv = nn.Conv2d(
            channels,
            channels,
            kernel_size,
            padding="same",
            groups=channels,
        )
        self.base_scale = _ScaleModule([1, channels, 1, 1])
        self.wavelet_convs = nn.ModuleList(
            [
                nn.Conv2d(
                    channels * 4,
                    channels * 4,
                    kernel_size,
                    padding="same",
                    groups=channels * 4,
                    bias=False,
                )
                for _ in range(levels)
            ]
        )
        self.wavelet_scale = nn.ModuleList(
            [_ScaleModule([1, channels * 4, 1, 1], 0.1) for _ in range(levels)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low_levels, high_levels, shapes = [], [], []
        current = x
        for level in range(self.wt_levels):
            shapes.append(current.shape)
            if current.shape[-2] % 2 or current.shape[-1] % 2:
                current = F.pad(
                    current,
                    (0, current.shape[-1] % 2, 0, current.shape[-2] % 2),
                )
            coefficients = self.wt_function(current)
            current = coefficients[:, :, 0]
            filtered = self.wavelet_scale[level](
                self.wavelet_convs[level](coefficients.flatten(1, 2))
            ).reshape_as(coefficients)
            low_levels.append(filtered[:, :, 0] * self.low_freq_decay)
            high_levels.append(filtered[:, :, 1:4])

        reconstructed = 0
        for level in range(self.wt_levels - 1, -1, -1):
            coefficients = torch.cat(
                [(low_levels[level] + reconstructed).unsqueeze(2), high_levels[level]],
                dim=2,
            )
            reconstructed = self.iwt_function(coefficients)
            reconstructed = reconstructed[:, :, : shapes[level][2], : shapes[level][3]]
        return self.base_scale(self.base_conv(x)) + reconstructed


class WTRefine(nn.Module):
    def __init__(self, in_channels: int = 32, hidden_channels: int = 32):
        super().__init__()
        self.inproj = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1, bias=False),
            nn.ReLU(),
        )
        self.depthwise = WTConv2d(hidden_channels)
        self.outproj = nn.Sequential(
            nn.Conv2d(hidden_channels, 1, 3, padding=1, bias=False),
            nn.PReLU(),
        )
        self.disp_clip = nn.ReLU()

    def forward(
        self, feature: torch.Tensor, disparity: torch.Tensor
    ) -> torch.Tensor:
        residual = self.depthwise(self.inproj(feature))
        residual = F.interpolate(
            residual, size=disparity.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.disp_clip(disparity + self.outproj(residual)[:, 0])
