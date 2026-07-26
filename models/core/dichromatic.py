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

    def forward(
        self,
        rgb: torch.Tensor,
        return_descriptor: bool = False,
    ):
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
        features = features * diffuse_confidence.sqrt()
        if not return_descriptor:
            return features
        descriptor = torch.cat(
            (
                log_chromaticity,
                log_intensity.clamp(-6.0, 0.0) / 6.0,
                specular_score,
            ),
            dim=1,
        )
        descriptor = F.interpolate(
            descriptor,
            size=features.shape[-2:],
            mode="area",
        )
        return features, descriptor


class RadiometricTransportGate(nn.Module):
    """Predict where the current correspondence violates image formation."""

    def __init__(self, descriptor_dim: int = 5) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(descriptor_dim * 3, 16, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 1, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(
        self,
        left: torch.Tensor,
        warped_right: torch.Tensor,
    ) -> torch.Tensor:
        inputs = torch.cat(
            (left, warped_right, (left - warped_right).abs()),
            dim=1,
        )
        return torch.sigmoid(self.network(inputs))


class CandidateRadiometricTransport(nn.Module):
    """Predict a residual for every candidate in a local correlation volume."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv3d(3, 16, 1),
            nn.GELU(),
            nn.Conv3d(16, 1, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(
        self,
        raw_correlation: torch.Tensor,
        invariant_correlation: torch.Tensor,
        descriptor_discrepancy: torch.Tensor,
    ) -> torch.Tensor:
        inputs = torch.stack(
            (
                raw_correlation,
                invariant_correlation,
                descriptor_discrepancy,
            ),
            dim=1,
        )
        return self.network(inputs).squeeze(1)
