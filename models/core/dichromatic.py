"""Dichromatic features for illumination-robust endoscopic stereo matching."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DichromaticFeatureExtractor(nn.Module):
    """Encode chromaticity and log-intensity gradients at quarter resolution."""

    def __init__(self, output_dim: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(7, 16, 3, stride=2, padding=1),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, output_dim, 3, stride=2, padding=1),
            nn.GroupNorm(8, output_dim),
            nn.GELU(),
        )

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        rgb = rgb.clamp(1e-4, 1.0)
        log_rgb = rgb.log()
        log_chromaticity = log_rgb - log_rgb.mean(dim=1, keepdim=True)

        intensity = rgb.mean(dim=1, keepdim=True)
        log_intensity = intensity.log()
        gradient_x = F.pad(
            log_intensity[..., :, 1:] - log_intensity[..., :, :-1],
            (0, 1, 0, 0),
        )
        gradient_y = F.pad(
            log_intensity[..., 1:, :] - log_intensity[..., :-1, :],
            (0, 0, 0, 1),
        )

        maximum = rgb.amax(dim=1, keepdim=True)
        minimum = rgb.amin(dim=1, keepdim=True)
        saturation = (maximum - minimum) / maximum.clamp_min(1e-4)
        specular_score = minimum * (1.0 - saturation)
        inputs = torch.cat(
            (
                log_chromaticity,
                gradient_x,
                gradient_y,
                saturation,
                specular_score,
            ),
            dim=1,
        )
        features = self.encoder(inputs)
        diffuse_confidence = F.interpolate(
            1.0 - specular_score,
            size=features.shape[-2:],
            mode="area",
        ).clamp_min(0.1)
        features = F.normalize(features, dim=1) * features.shape[1] ** 0.5
        return features * diffuse_confidence.sqrt()
