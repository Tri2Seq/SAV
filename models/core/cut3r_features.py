from __future__ import annotations

import contextlib
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import PIL
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


@dataclass(frozen=True)
class CUT3RGeometry:
    height: int
    width: int
    resized_height: int
    resized_width: int
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def crop_height(self) -> int:
        return self.y1 - self.y0

    @property
    def crop_width(self) -> int:
        return self.x1 - self.x0


def cut3r_geometry(height: int, width: int) -> CUT3RGeometry:
    if height == width:
        raise ValueError("The frozen CUT3R pilot contract excludes square inputs")
    long_edge = max(height, width)
    resized_width = int(round(width * 512 / long_edge))
    resized_height = int(round(height * 512 / long_edge))
    center_x = resized_width // 2
    center_y = resized_height // 2
    half_width = ((2 * center_x) // 16) * 8
    half_height = ((2 * center_y) // 16) * 8
    return CUT3RGeometry(
        height=height,
        width=width,
        resized_height=resized_height,
        resized_width=resized_width,
        x0=center_x - half_width,
        y0=center_y - half_height,
        x1=center_x + half_width,
        y1=center_y + half_height,
    )


def _normalized_grid(
    x: torch.Tensor,
    y: torch.Tensor,
    source_width: int,
    source_height: int,
) -> torch.Tensor:
    grid_x = 2 * (x + 0.5) / source_width - 1
    grid_y = 2 * (y + 0.5) / source_height - 1
    return torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)


def inverse_grid(
    geometry: CUT3RGeometry,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    output_y, output_x = torch.meshgrid(
        torch.arange(geometry.height, device=device, dtype=dtype),
        torch.arange(geometry.width, device=device, dtype=dtype),
        indexing="ij",
    )
    crop_x = (
        (output_x + 0.5) * geometry.resized_width / geometry.width
        - 0.5
        - geometry.x0
    )
    crop_y = (
        (output_y + 0.5) * geometry.resized_height / geometry.height
        - 0.5
        - geometry.y0
    )
    return _normalized_grid(
        crop_x,
        crop_y,
        geometry.crop_width,
        geometry.crop_height,
    )


def forward_grid(
    geometry: CUT3RGeometry,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    crop_y, crop_x = torch.meshgrid(
        torch.arange(geometry.crop_height, device=device, dtype=dtype),
        torch.arange(geometry.crop_width, device=device, dtype=dtype),
        indexing="ij",
    )
    canvas_x = (
        (crop_x + geometry.x0 + 0.5)
        * geometry.width
        / geometry.resized_width
        - 0.5
    )
    canvas_y = (
        (crop_y + geometry.y0 + 0.5)
        * geometry.height
        / geometry.resized_height
        - 0.5
    )
    return _normalized_grid(
        canvas_x,
        canvas_y,
        geometry.width,
        geometry.height,
    )


def crop_to_canvas(
    features: torch.Tensor,
    geometry: CUT3RGeometry,
) -> tuple[torch.Tensor, torch.Tensor]:
    grid = inverse_grid(geometry, features.device, features.dtype)
    grid = grid.expand(features.shape[0], -1, -1, -1)
    mapped = F.grid_sample(
        features,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    valid = F.grid_sample(
        features.new_ones(features.shape[0], 1, *features.shape[-2:]),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    return mapped, valid >= 1 - 1e-6


def spatially_match_vda(
    features: torch.Tensor,
    geometry: CUT3RGeometry,
) -> tuple[torch.Tensor, torch.Tensor]:
    grid = forward_grid(geometry, features.device, features.dtype)
    grid = grid.expand(features.shape[0], -1, -1, -1)
    cropped = F.grid_sample(
        features,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    cropped_valid = F.grid_sample(
        features.new_ones(features.shape[0], 1, *features.shape[-2:]),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    mapped, inverse_valid = crop_to_canvas(cropped, geometry)
    inverse = inverse_grid(geometry, features.device, features.dtype)
    inverse = inverse.expand(features.shape[0], -1, -1, -1)
    forward_valid = F.grid_sample(
        cropped_valid,
        inverse,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    valid = inverse_valid & (forward_valid >= 1 - 1e-6)
    return mapped, valid


def attachment_valid_mask(valid: torch.Tensor) -> torch.Tensor:
    return F.avg_pool2d(valid.float(), 4, stride=4) >= 1 - 1e-6


def widened_attachment(native: nn.Conv2d) -> nn.Conv2d:
    if (
        native.in_channels != 32
        or native.out_channels != 32
        or native.kernel_size != (4, 4)
        or native.stride != (4, 4)
    ):
        raise ValueError("Unexpected native VDA attachment")
    widened = nn.Conv2d(128, 32, kernel_size=4, stride=4, bias=native.bias is not None)
    with torch.no_grad():
        widened.weight.copy_(native.weight.repeat(1, 4, 1, 1) / 4)
        if native.bias is not None:
            widened.bias.copy_(native.bias)
    return widened


class CUT3RFeatureExtractor(nn.Module):
    VALID_STATE_MODES = ("stateful", "reset_history")

    def __init__(
        self,
        source_root: Path,
        checkpoint: Path,
        state_mode: str,
        device: torch.device,
    ) -> None:
        super().__init__()
        if state_mode not in self.VALID_STATE_MODES:
            raise ValueError(f"Unknown CUT3R state mode: {state_mode}")

        source_root = Path(source_root).resolve()
        checkpoint = Path(checkpoint).resolve()
        source_path = str(source_root / "src")
        if source_path not in sys.path:
            sys.path.insert(0, source_path)

        from dust3r.model import ARCroco3DStereo
        from dust3r.utils.image import ImgNorm, _resize_pil_image

        model = ARCroco3DStereo.from_pretrained(str(checkpoint))
        model.requires_grad_(False)
        model.to(device).eval()

        object.__setattr__(self, "model", model)
        object.__setattr__(self, "_image_normalize", ImgNorm)
        object.__setattr__(self, "_resize_pil_image", _resize_pil_image)
        self.state_mode = state_mode
        self._captured: list[torch.Tensor] = []
        self._hook_handle = None
        self._register_hook()
        self.last_valid_mask: torch.Tensor | None = None

    def _register_hook(self) -> None:
        module = self.model.downstream_head.dpt_self.head[4]
        self._hook_handle = module.register_forward_pre_hook(self._capture_feature)

    def _capture_feature(
        self,
        _module: nn.Module,
        inputs: tuple[torch.Tensor, ...],
    ) -> None:
        self._captured.append(inputs[0].detach().float())

    def set_state_mode(self, state_mode: str) -> None:
        if state_mode not in self.VALID_STATE_MODES:
            raise ValueError(f"Unknown CUT3R state mode: {state_mode}")
        self.state_mode = state_mode

    def _preprocess(
        self,
        normalized_images: torch.Tensor,
    ) -> tuple[list[dict[str, torch.Tensor]], CUT3RGeometry]:
        _, frames, _, height, width = normalized_images.shape
        geometry = cut3r_geometry(height, width)
        mean = normalized_images.new_tensor([0.485, 0.456, 0.406]).view(
            1, 1, 3, 1, 1
        )
        std = normalized_images.new_tensor([0.229, 0.224, 0.225]).view(
            1, 1, 3, 1, 1
        )
        uint8_rgb = (
            ((normalized_images.float() * std + mean).clamp(0, 1) * 255)
            .round()
            .to(torch.uint8)
            .cpu()
        )

        views = []
        for frame_index in range(frames):
            array = uint8_rgb[0, frame_index].permute(1, 2, 0).numpy()
            image = Image.fromarray(array)
            resized = self._resize_pil_image(image, 512)
            if resized.size != (
                geometry.resized_width,
                geometry.resized_height,
            ):
                raise RuntimeError("CUT3R resize geometry mismatch")
            cropped = resized.crop(
                (geometry.x0, geometry.y0, geometry.x1, geometry.y1)
            )
            image_tensor = self._image_normalize(cropped).unsqueeze(0)
            image_tensor = image_tensor.to(
                normalized_images.device,
                dtype=torch.float32,
            )
            views.append(
                {
                    "img": image_tensor,
                    "ray_map": torch.full(
                        (
                            1,
                            6,
                            geometry.crop_height,
                            geometry.crop_width,
                        ),
                        torch.nan,
                        device=normalized_images.device,
                    ),
                    "true_shape": torch.tensor(
                        [[geometry.crop_height, geometry.crop_width]],
                        device=normalized_images.device,
                    ),
                    "idx": frame_index,
                    "instance": str(frame_index),
                    "camera_pose": torch.eye(
                        4,
                        device=normalized_images.device,
                    ).unsqueeze(0),
                    "img_mask": torch.tensor(
                        [True],
                        device=normalized_images.device,
                    ),
                    "ray_mask": torch.tensor(
                        [False],
                        device=normalized_images.device,
                    ),
                    "update": torch.tensor(
                        [True],
                        device=normalized_images.device,
                    ),
                    "reset": torch.tensor(
                        [False],
                        device=normalized_images.device,
                    ),
                }
            )
        return views, geometry

    @contextlib.contextmanager
    def _assert_initial_pose_memory(self, initial_memory: torch.Tensor):
        retriever = self.model.pose_retriever
        original = retriever.inquire

        def checked(query: torch.Tensor, memory: torch.Tensor):
            if not torch.equal(memory, initial_memory):
                raise RuntimeError("Reset-history pose memory was not initial memory")
            return original(query, memory)

        retriever.inquire = checked
        try:
            yield
        finally:
            retriever.inquire = original

    def _run_reset_history(self, views: list[dict[str, torch.Tensor]]) -> None:
        (features, positions, shapes), state = self.model._forward_encoder(views)
        initial_state, initial_memory, _, state_position, _ = state
        for frame_index in range(len(views)):
            context = (
                self._assert_initial_pose_memory(initial_memory)
                if frame_index > 0
                else contextlib.nullcontext()
            )
            with context:
                self.model._forward_decoder_step(
                    views,
                    frame_index,
                    feat_i=features[frame_index],
                    pos_i=positions[frame_index],
                    shape_i=shapes[frame_index],
                    init_state_feat=initial_state,
                    init_mem=initial_memory,
                    state_feat=initial_state.clone(),
                    state_pos=state_position,
                    mem=initial_memory.clone(),
                )

    @torch.no_grad()
    def forward(self, normalized_images: torch.Tensor) -> torch.Tensor:
        batch, frames, channels, height, width = normalized_images.shape
        if batch != 1:
            raise ValueError(f"CUT3R extraction requires B=1, got {batch}")
        if channels != 3:
            raise ValueError(f"Expected RGB input, got {channels} channels")

        views, geometry = self._preprocess(normalized_images)
        self._captured = []
        if self.state_mode == "stateful":
            self.model(views)
        else:
            self._run_reset_history(views)
        if len(self._captured) != frames:
            raise RuntimeError(
                f"Expected {frames} CUT3R features, captured {len(self._captured)}"
            )

        cropped = torch.cat(self._captured, dim=0)
        mapped, valid = crop_to_canvas(cropped, geometry)
        self.last_valid_mask = attachment_valid_mask(valid[:1]).detach()
        output = mapped.unflatten(0, (batch, frames)).float()
        expected = (batch, frames, 128, height, width)
        if output.shape != expected:
            raise RuntimeError(
                f"Unexpected CUT3R feature shape {tuple(output.shape)}, expected {expected}"
            )
        if not torch.isfinite(output).all():
            raise RuntimeError("CUT3R produced non-finite features")
        return output.detach()


def runtime_versions() -> dict[str, str]:
    import torchvision

    return {
        "pillow": PIL.__version__,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
    }
