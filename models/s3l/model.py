"""Paper-level S3L model assembled from DSCF, MSSA, and staged heads.

The public S3L repository does not contain model code. This implementation
therefore follows the equations and tensor contracts in the TMI paper while
keeping every paper-specific assumption explicit in the source.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import scale_intrinsics, transformation_from_parameters, warp_source_to_target
from .modules import ConvNormAct, DSCF, DisparityDistribution, MSSA


class GlobalLocalBlock(nn.Module):
    """Lightweight local/global fusion used as the FIT-compatible encoder block."""

    def __init__(self, channels: int, heads: int = 4, global_grid: tuple[int, int] = (16, 20)) -> None:
        super().__init__()
        self.global_grid = global_grid
        self.local = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=2, dilation=2, groups=channels, bias=False),
            nn.GroupNorm(min(8, channels), channels),
            nn.ELU(inplace=True),
            nn.Conv2d(channels, channels, 1, bias=False),
        )
        self.norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.fuse = ConvNormAct(2 * channels, channels)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        local = self.local(value)
        pooled_size = tuple(min(size, limit) for size, limit in zip(value.shape[-2:], self.global_grid))
        pooled = F.adaptive_avg_pool2d(value, pooled_size)
        sequence = pooled.flatten(2).transpose(1, 2)
        sequence = self.norm(sequence)
        global_value = self.attention(sequence, sequence, sequence, need_weights=False)[0]
        global_value = global_value.transpose(1, 2).reshape_as(pooled)
        global_value = F.interpolate(global_value, value.shape[-2:], mode="bilinear", align_corners=False)
        return value + self.fuse(torch.cat((local, global_value), dim=1))


class S3LEncoder(nn.Module):
    def __init__(self, channels: tuple[int, int, int] = (32, 64, 96)) -> None:
        super().__init__()
        c2, c4, c8 = channels
        self.stem = nn.Sequential(ConvNormAct(3, c2, 5), nn.Conv2d(c2, c2, 3, stride=2, padding=1))
        self.stage2 = GlobalLocalBlock(c2)
        self.down4 = nn.Sequential(ConvNormAct(c2, c4), nn.Conv2d(c4, c4, 3, stride=2, padding=1))
        self.stage4 = GlobalLocalBlock(c4)
        self.down8 = nn.Sequential(ConvNormAct(c4, c8), nn.Conv2d(c8, c8, 3, stride=2, padding=1))
        self.stage8 = GlobalLocalBlock(c8)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feature2 = self.stage2(self.stem(image))
        feature4 = self.stage4(self.down4(feature2))
        feature8 = self.stage8(self.down8(feature4))
        return feature2, feature4, feature8


class PoseNet(nn.Module):
    """Monodepth2-style relative pose head for temporal reprojection."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(6, 16, 7, stride=2, padding=3), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 5, stride=2, padding=2), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.ReLU(inplace=True),
        )
        self.pose = nn.Conv2d(256, 6, 1)
        nn.init.zeros_(self.pose.weight)
        nn.init.zeros_(self.pose.bias)

    def forward(self, target: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        params = 0.01 * self.pose(self.encoder(torch.cat((target, source), dim=1))).mean(dim=(-2, -1))
        return transformation_from_parameters(params[:, :3], params[:, 3:])


@dataclass
class S3LModelOutput:
    stereo_logits: torch.Tensor
    stereo_probability: torch.Tensor
    stereo_disparity: torch.Tensor
    stereo_depth: torch.Tensor
    auxiliary_stereo_probability: torch.Tensor
    auxiliary_stereo_disparity: torch.Tensor
    auxiliary_stereo_depth: torch.Tensor
    mono_logits: torch.Tensor
    mono_probability: torch.Tensor
    mono_disparity: torch.Tensor
    mono_depth: torch.Tensor
    source_from_target: torch.Tensor
    diagnostics: dict[str, list[torch.Tensor]] = field(default_factory=dict)


@dataclass
class S3LRecurrentState:
    previous_features: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    previous_left: torch.Tensor
    hidden8: torch.Tensor
    hidden4: torch.Tensor


class S3LDepthModel(nn.Module):
    """Siamese stereo-video model reproducing the four S3L innovations."""

    def __init__(
        self,
        feature_channels: tuple[int, int, int] = (32, 64, 96),
        decoder_channels: int = 64,
        hidden_channels: int = 64,
        cost_groups: int = 8,
        disparity_min: float = 2.0,
        disparity_max: float = 164.0,
        disparity_levels: int = 49,
    ) -> None:
        super().__init__()
        self.encoder = S3LEncoder(feature_channels)
        self.pose = PoseNet()
        self.distribution = DisparityDistribution(disparity_min, disparity_max, disparity_levels)
        self.lateral2 = nn.Conv2d(feature_channels[0], decoder_channels, 1)
        self.lateral4 = nn.Conv2d(feature_channels[1], decoder_channels, 1)
        self.lateral8 = nn.Conv2d(feature_channels[2], decoder_channels, 1)
        self.dscf8 = DSCF(decoder_channels, cost_groups, disparities=21)
        self.mssa8 = MSSA(decoder_channels, hidden_channels)
        self.merge4 = ConvNormAct(2 * decoder_channels, decoder_channels)
        self.dscf4 = DSCF(decoder_channels, cost_groups, disparities=41)
        self.mssa4 = MSSA(decoder_channels, hidden_channels)
        self.dscf_final = DSCF(decoder_channels, cost_groups, disparities=41)
        self.merge2 = ConvNormAct(2 * decoder_channels, decoder_channels)
        self.stereo_head = nn.Sequential(ConvNormAct(decoder_channels, decoder_channels), nn.Conv2d(decoder_channels, disparity_levels, 3, padding=1))
        self.mono_head = nn.Sequential(ConvNormAct(feature_channels[0], decoder_channels), nn.Conv2d(decoder_channels, disparity_levels, 3, padding=1))
        self.training_stage = 3

    @staticmethod
    def _flatten_video(video: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        if video.ndim != 5:
            raise ValueError(f"Expected [B,T,C,H,W], received {tuple(video.shape)}")
        batch, time = video.shape[:2]
        return video.flatten(0, 1), batch, time

    def _warp_history(
        self,
        previous: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        target_depth: torch.Tensor,
        intrinsics: torch.Tensor,
        source_from_target: torch.Tensor,
        full_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        warped = []
        for source in previous:
            size = source.shape[-2:]
            depth = F.interpolate(target_depth, size, mode="bilinear", align_corners=False)
            k = scale_intrinsics(intrinsics, full_size, size)
            value, _ = warp_source_to_target(source, depth, k, source_from_target)
            warped.append(value)
        return tuple(warped)  # type: ignore[return-value]

    def _decode_frame(
        self,
        left: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        right: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        previous: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        hidden8: torch.Tensor | None,
        hidden4: torch.Tensor | None,
        output_size: tuple[int, int],
        temporal_enabled: bool,
        stereo_enabled: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        l2, l4, l8 = left
        r2, r4, r8 = right
        p2, p4, p8 = previous
        l8p, r8p, p8p = self.lateral8(l8), self.lateral8(r8), self.lateral8(p8)
        p4p = self.lateral4(p4)
        out8 = self.dscf8(
            l8p, r8p, p4p, p8p,
            temporal_enabled=temporal_enabled, stereo_enabled=stereo_enabled,
        )
        state8 = self.mssa8(
            out8.features, l8p, p4p, p8p, hidden8, out8.spatial_attention,
            temporal_enabled=temporal_enabled,
        )

        l4p = self.merge4(torch.cat((self.lateral4(l4), F.interpolate(state8.features, l4.shape[-2:], mode="bilinear", align_corners=False)), dim=1))
        r4p = self.merge4(torch.cat((self.lateral4(r4), F.interpolate(r8p, r4.shape[-2:], mode="bilinear", align_corners=False)), dim=1))
        p4p = self.lateral4(p4)
        out4 = self.dscf4(
            l4p, r4p, p4p, p8p,
            temporal_enabled=temporal_enabled, stereo_enabled=stereo_enabled,
        )
        state4 = self.mssa4(
            out4.features, self.lateral4(l4), p4p, p8p, hidden4,
            out4.spatial_attention, state8.hidden, temporal_enabled=temporal_enabled,
        )
        final = self.dscf_final(
            state4.features, r4p, p4p, p8p,
            temporal_enabled=temporal_enabled, stereo_enabled=stereo_enabled,
        )

        fine = self.merge2(torch.cat((self.lateral2(l2), F.interpolate(final.features, l2.shape[-2:], mode="bilinear", align_corners=False)), dim=1))
        logits = self.stereo_head(fine)
        logits = F.interpolate(logits, output_size, mode="bilinear", align_corners=False)
        diagnostics = {
            "stereo_cost": final.stereo_cost,
            "temporal_cost": final.temporal_cost,
            "fused_cost": final.fused_cost,
            "spatial_attention": final.spatial_attention,
        }
        return logits, state8.hidden, state4.hidden, diagnostics

    def forward(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        intrinsics: torch.Tensor,
        focal_baseline: torch.Tensor,
    ) -> S3LModelOutput:
        left_flat, batch, time = self._flatten_video(left)
        right_flat, right_batch, right_time = self._flatten_video(right)
        if (batch, time) != (right_batch, right_time):
            raise ValueError("Left and right video shapes disagree")
        full_size = left.shape[-2:]
        left_features_flat = self.encoder(left_flat)
        left_features = [value.unflatten(0, (batch, time)) for value in left_features_flat]
        if self.training_stage == 3:
            right_features = left_features
        else:
            right_features_flat = self.encoder(right_flat)
            right_features = [value.unflatten(0, (batch, time)) for value in right_features_flat]

        stereo_logits, auxiliary_stereo_logits, mono_logits, transforms = [], [], [], []
        diagnostics: dict[str, list[torch.Tensor]] = {key: [] for key in ("stereo_cost", "temporal_cost", "fused_cost", "spatial_attention")}
        previous_features = None
        hidden8 = hidden4 = None
        temporal_enabled = self.training_stage >= 2
        for index in range(time):
            current_left = tuple(value[:, index] for value in left_features)
            current_right = tuple(value[:, index] for value in right_features)
            mono_seed = self.mono_head(current_left[0])
            mono_seed = F.interpolate(mono_seed, full_size, mode="bilinear", align_corners=False)
            _, _, current_mono_depth = self.distribution(mono_seed, focal_baseline)
            if index == 0 or self.training_stage == 1:
                source_from_target = torch.eye(4, device=left.device, dtype=left.dtype).expand(batch, 4, 4).clone()
                warped_previous = current_left
                if self.training_stage == 1:
                    hidden8 = hidden4 = None
            else:
                source_from_target = self.pose(left[:, index], left[:, index - 1])
                warped_previous = self._warp_history(previous_features, current_mono_depth, intrinsics, source_from_target, full_size)
            if self.training_stage == 3:
                # The final stage follows the paper's monocular-video path:
                # stereo evidence is absent, while temporal DSCF evidence and
                # MSSA state remain active in the shared decoder.
                logits, hidden8, hidden4, frame_diagnostics = self._decode_frame(
                    current_left, current_left, warped_previous, hidden8, hidden4,
                    full_size, temporal_enabled=True, stereo_enabled=False,
                )
                auxiliary_logits = logits.detach()
                mono = logits
            else:
                logits, hidden8, hidden4, frame_diagnostics = self._decode_frame(
                    current_left, current_right, warped_previous, hidden8, hidden4,
                    full_size, temporal_enabled, stereo_enabled=True,
                )
                mono = mono_seed
            if temporal_enabled and self.training_stage != 3:
                # The stage-1 stereo path is the fixed geometric teacher used by
                # the temporal and monocular stages. It shares weights but does
                # not carry history or recurrent state.
                with torch.no_grad():
                    auxiliary_logits, _, _, _ = self._decode_frame(
                        current_left, current_right, current_left, None, None,
                        full_size, False, stereo_enabled=True,
                    )
            elif self.training_stage != 3:
                auxiliary_logits = logits
            stereo_logits.append(logits)
            auxiliary_stereo_logits.append(auxiliary_logits)
            mono_logits.append(mono)
            transforms.append(source_from_target)
            for key, value in frame_diagnostics.items():
                diagnostics[key].append(value)
            previous_features = current_left

        stereo_logits_tensor = torch.stack(stereo_logits, dim=1)
        auxiliary_stereo_logits_tensor = torch.stack(auxiliary_stereo_logits, dim=1)
        mono_logits_tensor = torch.stack(mono_logits, dim=1)
        flat_stereo = stereo_logits_tensor.flatten(0, 1)
        flat_auxiliary_stereo = auxiliary_stereo_logits_tensor.flatten(0, 1)
        flat_mono = mono_logits_tensor.flatten(0, 1)
        repeated_fb = focal_baseline[:, None].expand(batch, time).reshape(-1)
        stereo_prob, stereo_disp, stereo_depth = self.distribution(flat_stereo, repeated_fb)
        auxiliary_prob, auxiliary_disp, auxiliary_depth = self.distribution(flat_auxiliary_stereo, repeated_fb)
        mono_prob, mono_disp, mono_depth = self.distribution(flat_mono, repeated_fb)
        restore = lambda value: value.unflatten(0, (batch, time))
        return S3LModelOutput(
            stereo_logits=stereo_logits_tensor,
            stereo_probability=restore(stereo_prob),
            stereo_disparity=restore(stereo_disp),
            stereo_depth=restore(stereo_depth),
            auxiliary_stereo_probability=restore(auxiliary_prob),
            auxiliary_stereo_disparity=restore(auxiliary_disp),
            auxiliary_stereo_depth=restore(auxiliary_depth),
            mono_logits=mono_logits_tensor,
            mono_probability=restore(mono_prob),
            mono_disparity=restore(mono_disp),
            mono_depth=restore(mono_depth),
            source_from_target=torch.stack(transforms, dim=1),
            diagnostics=diagnostics,
        )

    def forward_step(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        intrinsics: torch.Tensor,
        focal_baseline: torch.Tensor,
        state: S3LRecurrentState | None = None,
    ) -> tuple[S3LModelOutput, S3LRecurrentState]:
        """Process one stereo frame while preserving causal clip state."""
        if left.ndim != 4 or right.shape != left.shape:
            raise ValueError("forward_step expects matching [B,3,H,W] stereo images")
        full_size = left.shape[-2:]
        current_left = self.encoder(left)
        current_right = current_left if self.training_stage == 3 else self.encoder(right)
        mono_seed = F.interpolate(self.mono_head(current_left[0]), full_size, mode="bilinear", align_corners=False)
        _, _, mono_depth = self.distribution(mono_seed, focal_baseline)
        temporal_enabled = self.training_stage >= 2
        if state is None or not temporal_enabled:
            source_from_target = torch.eye(4, device=left.device, dtype=left.dtype).expand(left.shape[0], 4, 4).clone()
            warped_previous = current_left
            hidden8 = hidden4 = None
        else:
            source_from_target = self.pose(left, state.previous_left)
            warped_previous = self._warp_history(
                state.previous_features, mono_depth, intrinsics, source_from_target, full_size
            )
            hidden8, hidden4 = state.hidden8, state.hidden4
        if self.training_stage == 3:
            logits, hidden8, hidden4, frame_diagnostics = self._decode_frame(
                current_left, current_left, warped_previous, hidden8, hidden4,
                full_size, temporal_enabled=True, stereo_enabled=False,
            )
            auxiliary_logits = logits
            mono = logits
        else:
            logits, hidden8, hidden4, frame_diagnostics = self._decode_frame(
                current_left, current_right, warped_previous, hidden8, hidden4,
                full_size, temporal_enabled, stereo_enabled=True,
            )
            mono = mono_seed
        if temporal_enabled and self.training_stage != 3:
            auxiliary_logits, _, _, _ = self._decode_frame(
                current_left, current_right, current_left, None, None,
                full_size, False, stereo_enabled=True,
            )
        elif self.training_stage != 3:
            auxiliary_logits = logits
        stereo_prob, stereo_disp, stereo_depth = self.distribution(logits, focal_baseline)
        auxiliary_prob, auxiliary_disp, auxiliary_depth = self.distribution(auxiliary_logits, focal_baseline)
        mono_prob, mono_disp, mono_depth = self.distribution(mono, focal_baseline)

        add_time = lambda value: value.unsqueeze(1)
        output = S3LModelOutput(
            stereo_logits=add_time(logits),
            stereo_probability=add_time(stereo_prob),
            stereo_disparity=add_time(stereo_disp),
            stereo_depth=add_time(stereo_depth),
            auxiliary_stereo_probability=add_time(auxiliary_prob),
            auxiliary_stereo_disparity=add_time(auxiliary_disp),
            auxiliary_stereo_depth=add_time(auxiliary_depth),
            mono_logits=add_time(mono),
            mono_probability=add_time(mono_prob),
            mono_disparity=add_time(mono_disp),
            mono_depth=add_time(mono_depth),
            source_from_target=add_time(source_from_target),
            diagnostics={key: [value] for key, value in frame_diagnostics.items()},
        )
        next_state = S3LRecurrentState(
            previous_features=tuple(value.detach() for value in current_left),
            previous_left=left.detach(),
            hidden8=hidden8.detach(),
            hidden4=hidden4.detach(),
        )
        return output, next_state

    def set_training_stage(self, stage: int) -> None:
        """Apply the paper's staged optimization schedule."""
        if stage not in {1, 2, 3}:
            raise ValueError(stage)
        self.training_stage = stage
        for module in self.modules():
            for parameter in module.parameters(recurse=False):
                parameter.requires_grad = True
        if stage == 1:
            for parameter in self.pose.parameters():
                parameter.requires_grad = False
            for parameter in self.mono_head.parameters():
                parameter.requires_grad = False
            for module in (self.dscf8, self.dscf4, self.dscf_final):
                for aligner in module.align[1:]:
                    for parameter in aligner.parameters():
                        parameter.requires_grad = False
            for module in (self.mssa8, self.mssa4):
                for parameter in module.parameters():
                    parameter.requires_grad = False
        elif stage == 3:
            # The training loop snapshots the epoch-29 stereo-temporal model as
            # teacher. The student freezes its encoder and motion estimator and
            # adapts the shared decoder to the no-stereo temporal path.
            for parameter in self.parameters():
                parameter.requires_grad = False
            trainable_modules = (
                self.lateral2, self.lateral4, self.lateral8,
                self.dscf8, self.mssa8, self.merge4,
                self.dscf4, self.mssa4, self.dscf_final,
                self.merge2, self.stereo_head, self.mono_head,
            )
            for module in trainable_modules:
                for parameter in module.parameters():
                    parameter.requires_grad = True
