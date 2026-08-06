"""EndoDAV temporal features injected into an Endo-IGEV update state."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F


def _load_igev(checkpoint: Path, openstereo_root: Path, train_iters: int):
    package_paths = {
        "stereo": openstereo_root / "stereo",
        "stereo.modeling": openstereo_root / "stereo/modeling",
        "stereo.modeling.models": openstereo_root / "stereo/modeling/models",
        "stereo.modeling.models.igev": (
            openstereo_root / "stereo/modeling/models/igev"
        ),
    }
    for name, path in package_paths.items():
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package

    extractor = importlib.import_module(
        "stereo.modeling.models.igev.extractor"
    )
    create_model = extractor.timm.create_model

    def create_compatible_model(*args, **kwargs):
        model = create_model(*args, **kwargs)
        if not hasattr(model, "act1"):
            model.act1 = nn.Identity()
        return model

    extractor.timm.create_model = create_compatible_model
    try:
        module = importlib.import_module(
            "stereo.modeling.models.igev.igev_stereo"
        )
        config = SimpleNamespace(
            MAX_DISP=384,
            HIDDEN_DIMS=[128, 128, 128],
            N_GRU_LAYERS=3,
            N_DOWNSAMPLE=2,
            SLOW_FAST_GRU=True,
            CORR_LEVELS=2,
            CORR_RADIUS=4,
            TRAIN_ITERS=train_iters,
            VALID_ITERS=train_iters,
        )
        model = module.IGEVStereo(config)
    finally:
        extractor.timm.create_model = create_model

    state = torch.load(checkpoint, map_location="cpu")
    state = state.get("model_state", state)
    state = {
        name: value
        for name, value in state.items()
        if not name.startswith("_teacher.")
    }
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    return model


def _load_endodav(checkpoint: Path, source_root: Path):
    sys.path.insert(0, str(source_root))
    module = importlib.import_module("models.endodav.endodav")
    model = module.endodav(
        encoder="vits",
        features=64,
        out_channels=[48, 96, 192, 384],
        r=4,
        lora_type="ssb",
        image_shape=(224, 280),
        residual_block_indexes=[],
        include_cls_token=True,
        temporal_lora=True,
        disable_conv_head=True,
    )
    source = torch.load(checkpoint, map_location="cpu")
    target = model.state_dict()
    compatible = {
        name: value
        for name, value in source.items()
        if name in target
        and hasattr(value, "shape")
        and value.shape == target[name].shape
    }
    model.load_state_dict(compatible, strict=True)
    model.requires_grad_(False)
    return model


class EndoIGEVVideo(nn.Module):
    def __init__(
        self,
        igev_checkpoint: Path,
        endodav_checkpoint: Path,
        openstereo_root: Path,
        endodav_root: Path,
        injection: str = "hidden",
        temporal_mode: str = "raw",
        train_iters: int = 6,
    ):
        super().__init__()
        self.igev = _load_igev(
            igev_checkpoint, openstereo_root, train_iters
        )
        self.endodav = _load_endodav(endodav_checkpoint, endodav_root)
        self.injection = injection
        self.temporal_mode = temporal_mode
        output_channels = 128 if injection == "hidden" else 384
        self.temporal_projection = nn.Conv2d(
            32, output_channels, kernel_size=1, bias=False
        )
        nn.init.zeros_(self.temporal_projection.weight)

        geometry = importlib.import_module(
            "stereo.modeling.models.igev.geometry"
        )
        submodule = importlib.import_module(
            "stereo.modeling.models.igev.submodule"
        )
        self.geometry_class = geometry.Combined_Geo_Encoding_Volume
        self.build_gwc_volume = submodule.build_gwc_volume
        self.disparity_regression = submodule.disparity_regression

    def train(self, mode: bool = True):
        super().train(mode)
        self.igev.eval()
        self.endodav.eval()
        return self

    @torch.no_grad()
    def _extract_endodav_features(self, left: torch.Tensor) -> torch.Tensor:
        captured = {}
        hook = self.endodav.head.scratch.output_conv1.register_forward_hook(
            lambda _module, _inputs, output: captured.update(feature=output)
        )
        try:
            self.endodav(left / 255.0)
        finally:
            hook.remove()
        return captured["feature"]

    @torch.no_grad()
    def _temporal_features(self, left: torch.Tensor) -> torch.Tensor:
        ordered = self._extract_endodav_features(left)
        if self.temporal_mode == "raw":
            return ordered
        if self.temporal_mode == "residual":
            batch, frames = left.shape[:2]
            singleton = self._extract_endodav_features(
                left.flatten(0, 1).unsqueeze(1)
            )
            return ordered - singleton
        raise ValueError(f"Unknown temporal mode: {self.temporal_mode}")

    @torch.no_grad()
    def _spatial_state(
        self, image1: torch.Tensor, image2: torch.Tensor
    ):
        model = self.igev
        image1 = (2 * (image1 / 255.0) - 1.0).contiguous()
        image2 = (2 * (image2 / 255.0) - 1.0).contiguous()
        features_left = model.feature(image1)
        features_right = model.feature(image2)
        stem_2x = model.stem_2(image1)
        stem_2y = model.stem_2(image2)
        stem_4x = model.stem_4(stem_2x)
        stem_4y = model.stem_4(stem_2y)
        features_left[0] = torch.cat((features_left[0], stem_4x), 1)
        features_right[0] = torch.cat((features_right[0], stem_4y), 1)

        match_left = model.desc(model.conv(features_left[0]))
        match_right = model.desc(model.conv(features_right[0]))
        volume = self.build_gwc_volume(
            match_left,
            match_right,
            model.args.MAX_DISP // 4,
            8,
        )
        volume = model.corr_stem(volume)
        volume = model.corr_feature_att(volume, features_left[0])
        volume = model.cost_agg(volume, features_left)
        probability = F.softmax(model.classifier(volume).squeeze(1), dim=1)
        disparity = self.disparity_regression(
            probability, model.args.MAX_DISP // 4
        )

        contexts = model.cnet(
            image1, num_layers=model.args.N_GRU_LAYERS
        )
        hidden = [torch.tanh(item[0]) for item in contexts]
        inputs = [torch.relu(item[1]) for item in contexts]
        inputs = [
            list(conv(item).chunk(3, dim=1))
            for item, conv in zip(inputs, model.context_zqr_convs)
        ]
        geometry = self.geometry_class(
            match_left.float(),
            match_right.float(),
            volume.float(),
            radius=model.args.CORR_RADIUS,
            num_levels=model.args.CORR_LEVELS,
        )
        batch, _, height, width = match_left.shape
        coords = torch.arange(
            width,
            device=match_left.device,
            dtype=match_left.dtype,
        ).reshape(1, 1, width, 1).repeat(batch, height, 1, 1)
        return stem_2x, hidden, inputs, geometry, coords, disparity

    def forward(
        self, left: torch.Tensor, right: torch.Tensor
    ) -> list[torch.Tensor]:
        batch, frames, _, _, _ = left.shape
        temporal = self._temporal_features(left)
        image1 = left.flatten(0, 1)
        image2 = right.flatten(0, 1)
        (
            stem_2x,
            hidden,
            inputs,
            geometry,
            coords,
            disparity,
        ) = self._spatial_state(image1, image2)

        temporal = F.interpolate(
            temporal,
            size=hidden[0].shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        temporal = self.temporal_projection(temporal)
        if self.injection == "hidden":
            hidden[0] = hidden[0] + temporal
        elif self.injection == "context":
            for index, residual in enumerate(temporal.chunk(3, dim=1)):
                inputs[0][index] = inputs[0][index] + residual
        else:
            raise ValueError(f"Unknown injection target: {self.injection}")

        predictions = []
        model = self.igev
        for _ in range(model.args.TRAIN_ITERS):
            disparity = disparity.detach()
            geometry_feature = geometry(disparity, coords)
            if model.args.SLOW_FAST_GRU:
                hidden = model.update_block(
                    hidden,
                    inputs,
                    iter16=True,
                    iter08=False,
                    iter04=False,
                    update=False,
                )
                hidden = model.update_block(
                    hidden,
                    inputs,
                    iter16=True,
                    iter08=True,
                    iter04=False,
                    update=False,
                )
            hidden, mask_feature, delta = model.update_block(
                hidden,
                inputs,
                geometry_feature,
                disparity,
                iter16=True,
                iter08=True,
            )
            disparity = disparity + delta
            prediction = model.upsample_disp(
                disparity, mask_feature, stem_2x
            )
            predictions.append(
                prediction.unflatten(0, (batch, frames))
            )
        return predictions
