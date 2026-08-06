from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class StreamVGGTFeatureExtractor(nn.Module):
    """Frozen official StreamVGGT depth-head features with explicit cache controls."""

    VALID_STATE_MODES = ("ordered", "no_history", "singleton")

    def __init__(
        self,
        source_root: Path,
        checkpoint: Path,
        state_mode: str,
        device: torch.device,
    ) -> None:
        super().__init__()
        if state_mode not in self.VALID_STATE_MODES:
            raise ValueError(f"Unknown StreamVGGT state mode: {state_mode}")

        source_root = Path(source_root).resolve()
        checkpoint = Path(checkpoint).resolve()
        config_path = checkpoint.parent / "config.json"
        config = json.loads(config_path.read_text())
        expected_config = {
            "embed_dim": 1024,
            "img_size": 518,
            "patch_size": 14,
        }
        if config != expected_config:
            raise ValueError(
                f"Unexpected StreamVGGT configuration: {config}"
            )

        source_path = str(source_root / "src")
        if source_path not in sys.path:
            sys.path.insert(0, source_path)
        from safetensors.torch import load_model
        from streamvggt.models.streamvggt import StreamVGGT

        model = StreamVGGT(**config)
        missing, unexpected = load_model(model, checkpoint, strict=True)
        if missing or unexpected:
            raise RuntimeError(
                "StreamVGGT checkpoint mismatch: "
                f"missing={sorted(missing)} unexpected={sorted(unexpected)}"
            )
        model.camera_head = None
        model.point_head = None
        model.track_head = None
        model.requires_grad_(False)
        model.to(device).eval()

        self.model = model
        self.state_mode = state_mode
        self._token_substitution_active = False
        self._hooked_feature: torch.Tensor | None = None
        self._hook_handle = model.depth_head.scratch.output_conv2[2].register_forward_pre_hook(
            self._capture_feature
        )

    def _capture_feature(
        self,
        _module: nn.Module,
        inputs: tuple[torch.Tensor, ...],
    ) -> None:
        self._hooked_feature = inputs[0].detach()

    def set_state_mode(self, state_mode: str) -> None:
        if state_mode not in self.VALID_STATE_MODES:
            raise ValueError(f"Unknown StreamVGGT state mode: {state_mode}")
        self.state_mode = state_mode

    @contextlib.contextmanager
    def _use_later_frame_tokens(self):
        if self._token_substitution_active:
            raise RuntimeError("Concurrent StreamVGGT token substitution")
        self._token_substitution_active = True
        aggregator = self.model.aggregator
        camera_first = aggregator.camera_token[:, :1].detach().clone()
        register_first = aggregator.register_token[:, :1].detach().clone()
        camera_later = aggregator.camera_token[:, 1:2].detach().clone()
        register_later = aggregator.register_token[:, 1:2].detach().clone()
        with torch.no_grad():
            aggregator.camera_token[:, :1].copy_(camera_later)
            aggregator.register_token[:, :1].copy_(register_later)
        if not torch.equal(
            aggregator.camera_token[:, :1], camera_later
        ) or not torch.equal(
            aggregator.register_token[:, :1], register_later
        ):
            raise RuntimeError("StreamVGGT later-token substitution failed")
        try:
            yield
        finally:
            with torch.no_grad():
                aggregator.camera_token[:, :1].copy_(camera_first)
                aggregator.register_token[:, :1].copy_(register_first)
            if not torch.equal(
                aggregator.camera_token[:, :1], camera_first
            ) or not torch.equal(
                aggregator.register_token[:, :1], register_first
            ):
                raise RuntimeError("StreamVGGT special-token restoration failed")
            self._token_substitution_active = False

    def _run_frame(
        self,
        image: torch.Tensor,
        past_key_values,
        use_cache: bool,
        use_later_tokens: bool,
    ):
        if use_later_tokens and (
            not use_cache
            or past_key_values is None
            or len(past_key_values) != self.model.aggregator.depth
            or any(value is not None for value in past_key_values)
        ):
            raise RuntimeError(
                "Matched no-history requires a fresh all-None incremental cache"
            )
        token_context = (
            self._use_later_frame_tokens()
            if use_later_tokens
            else contextlib.nullcontext()
        )
        with token_context, torch.amp.autocast(
            "cuda", dtype=torch.bfloat16
        ):
            aggregator_output = self.model.aggregator(
                image[:, None],
                past_key_values=past_key_values,
                use_cache=use_cache,
            )
        if use_cache:
            tokens, patch_start_idx, past_key_values = aggregator_output
        else:
            tokens, patch_start_idx = aggregator_output

        self._hooked_feature = None
        with torch.amp.autocast("cuda", enabled=False):
            self.model.depth_head(
                tokens,
                images=image[:, None],
                patch_start_idx=patch_start_idx,
            )
        if self._hooked_feature is None:
            raise RuntimeError("StreamVGGT depth feature hook did not run")
        return self._hooked_feature, past_key_values

    @torch.no_grad()
    def forward(self, normalized_images: torch.Tensor) -> torch.Tensor:
        batch, frames, channels, height, width = normalized_images.shape
        if batch != 1:
            raise ValueError(
                f"StreamVGGT incremental extraction requires B=1, got {batch}"
            )
        if channels != 3:
            raise ValueError(f"Expected RGB input, got {channels} channels")

        mean = normalized_images.new_tensor([0.485, 0.456, 0.406]).view(
            1, 1, 3, 1, 1
        )
        std = normalized_images.new_tensor([0.229, 0.224, 0.225]).view(
            1, 1, 3, 1, 1
        )
        rgb = (normalized_images.float() * std + mean).clamp_(0, 1)
        target_width = 518
        target_height = round(height * target_width / width / 14) * 14
        rgb = F.interpolate(
            rgb.flatten(0, 1),
            size=(target_height, target_width),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).unflatten(0, (batch, frames))

        features = []
        cache = [None] * self.model.aggregator.depth
        for frame_index in range(frames):
            if self.state_mode == "ordered":
                feature, cache = self._run_frame(
                    rgb[:, frame_index],
                    past_key_values=cache,
                    use_cache=True,
                    use_later_tokens=False,
                )
            elif self.state_mode == "no_history":
                feature, _ = self._run_frame(
                    rgb[:, frame_index],
                    past_key_values=[None] * self.model.aggregator.depth,
                    use_cache=True,
                    use_later_tokens=frame_index > 0,
                )
            else:
                feature, _ = self._run_frame(
                    rgb[:, frame_index],
                    past_key_values=[None] * self.model.aggregator.depth,
                    use_cache=True,
                    use_later_tokens=False,
                )
            features.append(feature.unflatten(0, (batch, 1))[:, 0])

        output = torch.stack(features, dim=1).float()
        output = F.interpolate(
            output.flatten(0, 1),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        ).unflatten(0, (batch, frames))
        if output.shape != (batch, frames, 32, height, width):
            raise RuntimeError(
                f"Unexpected StreamVGGT feature shape: {tuple(output.shape)}"
            )
        if not torch.isfinite(output).all():
            raise RuntimeError("StreamVGGT produced non-finite features")
        return output.detach()
