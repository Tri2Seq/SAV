"""Frozen OpenStereo IGEV geometry evidence for SAV updates."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn


class FrozenIGEVGeometry:
    def __init__(self, checkpoint: Path, openstereo_root: Path):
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
        module = importlib.import_module(
            "stereo.modeling.models.igev.igev_stereo"
        )
        geometry = importlib.import_module(
            "stereo.modeling.models.igev.geometry"
        )
        submodule = importlib.import_module(
            "stereo.modeling.models.igev.submodule"
        )
        config = SimpleNamespace(
            MAX_DISP=384,
            HIDDEN_DIMS=[128, 128, 128],
            N_GRU_LAYERS=3,
            N_DOWNSAMPLE=2,
            SLOW_FAST_GRU=True,
            CORR_LEVELS=2,
            CORR_RADIUS=4,
            TRAIN_ITERS=22,
            VALID_ITERS=32,
        )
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
            self.model = module.IGEVStereo(config).cuda().eval()
        finally:
            extractor.timm.create_model = create_model
        state = torch.load(checkpoint, map_location="cpu")
        state = state.get("model_state", state)
        state = {
            name: value
            for name, value in state.items()
            if not name.startswith("_teacher.")
        }
        self.model.load_state_dict(state, strict=True)
        self.model.requires_grad_(False)
        self.geometry_class = geometry.Combined_Geo_Encoding_Volume
        self.build_gwc_volume = submodule.build_gwc_volume

    @torch.no_grad()
    def build(self, image1: torch.Tensor, image2: torch.Tensor):
        model = self.model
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
        return self.geometry_class(
            match_left.float(),
            match_right.float(),
            volume.float(),
            radius=model.args.CORR_RADIUS,
            num_levels=model.args.CORR_LEVELS,
        )

    def query(self, geometry, disparity: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = disparity.shape
        coords = torch.arange(
            width,
            device=disparity.device,
            dtype=disparity.dtype,
        ).reshape(1, 1, width, 1).repeat(batch, height, 1, 1)
        return geometry(disparity, coords)
