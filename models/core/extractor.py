import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import sys
import importlib
import timm
from einops import rearrange


class ResidualBlock(nn.Module):
    def __init__(self, in_planes, planes, norm_fn="group", stride=1):
        super(ResidualBlock, self).__init__()

        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, padding=1, stride=stride
        )
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)

        num_groups = planes // 8

        if norm_fn == "group":
            self.norm1 = nn.GroupNorm(num_groups=num_groups, num_channels=planes)
            self.norm2 = nn.GroupNorm(num_groups=num_groups, num_channels=planes)
            self.norm3 = nn.GroupNorm(num_groups=num_groups, num_channels=planes)

        elif norm_fn == "batch":
            self.norm1 = nn.BatchNorm2d(planes)
            self.norm2 = nn.BatchNorm2d(planes)
            self.norm3 = nn.BatchNorm2d(planes)

        elif norm_fn == "instance":
            self.norm1 = nn.InstanceNorm2d(planes, affine=False)
            self.norm2 = nn.InstanceNorm2d(planes, affine=False)
            self.norm3 = nn.InstanceNorm2d(planes, affine=False)

        elif norm_fn == "none":
            self.norm1 = nn.Sequential()
            self.norm2 = nn.Sequential()
            self.norm3 = nn.Sequential()

        self.downsample = nn.Sequential(
            nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride), self.norm3
        )

    def forward(self, x):
        y = x
        y = self.relu(self.norm1(self.conv1(y)))
        y = self.relu(self.norm2(self.conv2(y)))

        x = self.downsample(x)

        return self.relu(x + y)


class BasicEncoder(nn.Module):
    def __init__(self, input_dim=3, output_dim=128, norm_fn="batch", dropout=0.0):
        super(BasicEncoder, self).__init__()
        self.norm_fn = norm_fn

        if self.norm_fn == "group":
            self.norm1 = nn.GroupNorm(num_groups=8, num_channels=64)

        elif self.norm_fn == "batch":
            self.norm1 = nn.BatchNorm2d(64)

        elif self.norm_fn == "instance":
            self.norm1 = nn.InstanceNorm2d(64, affine=False)

        elif self.norm_fn == "none":
            self.norm1 = nn.Sequential()

        self.conv1 = nn.Conv2d(input_dim, 64, kernel_size=7, stride=2, padding=3)
        self.relu1 = nn.ReLU(inplace=True)

        self.in_planes = 64
        self.layer1 = self._make_layer(64, stride=1)
        self.layer2 = self._make_layer(96, stride=2)
        self.layer3 = self._make_layer(128, stride=1)

        # output convolution
        self.conv2 = nn.Conv2d(128, output_dim, kernel_size=1)

        self.dropout = None
        if dropout > 0:
            self.dropout = nn.Dropout2d(p=dropout)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d, nn.GroupNorm)):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def _make_layer(self, dim, stride=1):
        layer1 = ResidualBlock(self.in_planes, dim, self.norm_fn, stride=stride)
        layer2 = ResidualBlock(dim, dim, self.norm_fn, stride=1)
        layers = (layer1, layer2)

        self.in_planes = dim
        return nn.Sequential(*layers)

    def forward(self, x):

        # if input is list, combine batch dimension
        is_list = isinstance(x, tuple) or isinstance(x, list)
        if is_list:
            batch_dim = x[0].shape[0]
            x = torch.cat(x, dim=0)

        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu1(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.conv2(x)

        if self.dropout is not None:
            x = self.dropout(x)

        if is_list:
            x = torch.split(x, x.shape[0] // 2, dim=0)

        return x


class MultiBasicEncoder(nn.Module):
    def __init__(self, output_dim=[128], norm_fn='batch', dropout=0.0, downsample=3):
        super(MultiBasicEncoder, self).__init__()
        self.norm_fn = norm_fn
        self.downsample = downsample

        if self.norm_fn == 'group':
            self.norm1 = nn.GroupNorm(num_groups=8, num_channels=64)

        elif self.norm_fn == 'batch':
            self.norm1 = nn.BatchNorm2d(64)

        elif self.norm_fn == 'instance':
            self.norm1 = nn.InstanceNorm2d(64)

        elif self.norm_fn == 'none':
            self.norm1 = nn.Sequential()

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=1 + (downsample > 2), padding=3)
        self.relu1 = nn.ReLU(inplace=True)

        self.in_planes = 64
        self.layer1 = self._make_layer(64, stride=1)
        self.layer2 = self._make_layer(96, stride=1 + (downsample > 1))
        self.layer3 = self._make_layer(128, stride=1 + (downsample > 0))
        self.layer4 = self._make_layer(128, stride=2)
        self.layer5 = self._make_layer(128, stride=2)

        output_list = []
        for dim in output_dim:
            conv_out = nn.Sequential(
                ResidualBlock(128, 128, self.norm_fn, stride=1),
                nn.Conv2d(128, dim[2], 3, padding=1))
            output_list.append(conv_out)

        self.outputs08 = nn.ModuleList(output_list)

        output_list = []
        for dim in output_dim:
            conv_out = nn.Sequential(
                ResidualBlock(128, 128, self.norm_fn, stride=1),
                nn.Conv2d(128, dim[1], 3, padding=1))
            output_list.append(conv_out)

        self.outputs16 = nn.ModuleList(output_list)

        output_list = []
        for dim in output_dim:
            conv_out = nn.Conv2d(128, dim[0], 3, padding=1)
            output_list.append(conv_out)

        self.outputs32 = nn.ModuleList(output_list)

        if dropout > 0:
            self.dropout = nn.Dropout2d(p=dropout)
        else:
            self.dropout = None

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d, nn.GroupNorm)):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def _make_layer(self, dim, stride=1):
        layer1 = ResidualBlock(self.in_planes, dim, self.norm_fn, stride=stride)
        layer2 = ResidualBlock(dim, dim, self.norm_fn, stride=1)
        layers = (layer1, layer2)

        self.in_planes = dim
        return nn.Sequential(*layers)

    def forward(self, x, dual_inp=False, num_layers=3):

        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu1(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        if dual_inp:
            v = x
            x = x[:(x.shape[0]//2)]

        outputs08 = [f(x) for f in self.outputs08]
        if num_layers == 1:
            return (outputs08, v) if dual_inp else (outputs08,)

        y = self.layer4(x)
        outputs16 = [f(y) for f in self.outputs16]

        if num_layers == 2:
            return (outputs08, outputs16, v) if dual_inp else (outputs08, outputs16)

        z = self.layer5(y)
        outputs32 = [f(z) for f in self.outputs32]

        return (outputs08, outputs16, outputs32, v) if dual_inp else (outputs08, outputs16, outputs32)


class DepthExtractor(nn.Module):
    def __init__(self):
        super(DepthExtractor, self).__init__()

        thirdparty_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "./models/Video-Depth-Anything"))
        sys.path.append(thirdparty_path)
        videodepthanything_ppl = importlib.import_module(
            "stereoanyvideo.models.Video-Depth-Anything.video_depth_anything.video_depth"
        )
        model_configs = {
            'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
            'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        }
        encoder = 'vits'  # or 'vitl',

        self.depthanything = videodepthanything_ppl.VideoDepthAnything(**model_configs[encoder])
        self.depthanything.load_state_dict(torch.load(f'./models/Video-Depth-Anything/checkpoints/video_depth_anything_{encoder}.pth'))
        self.depthanything.eval()
        self.conv = nn.Conv2d(32, 32, kernel_size=4, stride=4)
        self.depth_backend = "vda"

    def enable_vda_base(self, checkpoint):
        module = type(self.depthanything)(
            encoder="vitb",
            features=128,
            out_channels=[96, 192, 384, 768],
        )
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        module.load_state_dict(state, strict=True)
        self.depthanything = module.eval()
        self.depth_backend = "vda_base"

    def _enable_vda_static_head(self, checkpoint, fuse):
        dpt_module = importlib.import_module(
            "stereoanyvideo.models.Video-Depth-Anything."
            "video_depth_anything.dpt"
        )
        static_head = dpt_module.DPTHead(
            384,
            features=64,
            out_channels=[48, 96, 192, 384],
        )
        source = torch.load(checkpoint, map_location="cpu", weights_only=True)
        head_state = {
            key.removeprefix("depth_head."): value
            for key, value in source.items()
            if key.startswith("depth_head.")
        }
        static_head.load_state_dict(head_state, strict=True)
        static_head.requires_grad_(False)
        self.static_head = static_head.eval()

        if fuse:
            fused = nn.Conv2d(64, 32, kernel_size=4, stride=4)
            with torch.no_grad():
                fused.weight.copy_(self.conv.weight.repeat(1, 2, 1, 1) / 2)
                fused.bias.copy_(self.conv.bias)
            self.conv = fused
            self.depth_backend = "vda_static_fusion"
        else:
            self.depth_backend = "vda_static"

    def enable_vda_static(self, checkpoint):
        self._enable_vda_static_head(checkpoint, fuse=False)

    def enable_vda_static_fusion(self, checkpoint):
        self._enable_vda_static_head(checkpoint, fuse=True)

    def enable_streamvggt(
        self,
        source_root,
        checkpoint,
        state_mode,
        device,
    ):
        from stereoanyvideo.models.core.streamvggt_features import (
            StreamVGGTFeatureExtractor,
        )

        extractor = StreamVGGTFeatureExtractor(
            source_root=source_root,
            checkpoint=checkpoint,
            state_mode=state_mode,
            device=device,
        )
        object.__setattr__(self, "_streamvggt_extractor", extractor)
        self.depth_backend = "streamvggt"

    def set_streamvggt_state_mode(self, state_mode):
        if self.depth_backend != "streamvggt":
            raise RuntimeError("StreamVGGT is not enabled")
        self._streamvggt_extractor.set_state_mode(state_mode)

    def enable_vda_wide(self):
        from stereoanyvideo.models.core.cut3r_features import widened_attachment

        self.conv = widened_attachment(self.conv)
        self.depth_backend = "vda_wide"

    def enable_cut3r(
        self,
        source_root,
        checkpoint,
        state_mode,
        device,
    ):
        from stereoanyvideo.models.core.cut3r_features import (
            CUT3RFeatureExtractor,
            widened_attachment,
        )

        self.conv = widened_attachment(self.conv)
        extractor = CUT3RFeatureExtractor(
            source_root=source_root,
            checkpoint=checkpoint,
            state_mode=state_mode,
            device=device,
        )
        object.__setattr__(self, "_cut3r_extractor", extractor)
        self.depth_backend = "cut3r"

    def set_cut3r_state_mode(self, state_mode):
        if self.depth_backend != "cut3r":
            raise RuntimeError("CUT3R is not enabled")
        self._cut3r_extractor.set_state_mode(state_mode)

    def cut3r_parameters(self):
        if self.depth_backend != "cut3r":
            return ()
        return tuple(self._cut3r_extractor.model.parameters())

    def streamvggt_parameters(self):
        if self.depth_backend != "streamvggt":
            return ()
        return tuple(self._streamvggt_extractor.parameters())

    def forward(self, x):
        # Store original height and width
        B, T, C, orig_h, orig_w = x.shape

        if self.depth_backend == "streamvggt":
            depth_features = self._streamvggt_extractor(x)
            return self.conv(depth_features.flatten(0, 1)).unflatten(0, (B, T))

        if self.depth_backend == "cut3r":
            depth_features = self._cut3r_extractor(x)
            return self.conv(depth_features.flatten(0, 1)).unflatten(0, (B, T))

        # Calculate new height and width divisible by 14
        new_h = (orig_h // 14) * 14
        new_w = (orig_w // 14) * 14

        # Resize input to be divisible by 14 for depthanything
        resized_input = F.interpolate(
            x.flatten(0, 1),
            size=(new_h, new_w),
            mode='bilinear',
            align_corners=False
        ).unflatten(0, (B, T))

        # Pass through depthanything
        if self.depth_backend in ("vda_static", "vda_static_fusion"):
            patch_h, patch_w = new_h // 14, new_w // 14
            features = self.depthanything.pretrained.get_intermediate_layers(
                resized_input.flatten(0, 1),
                self.depthanything.intermediate_layer_idx[
                    self.depthanything.encoder
                ],
                return_class_token=True,
            )
            spatial = self.static_head(
                features,
                patch_h,
                patch_w,
                return_features=True,
            )
            if self.depth_backend == "vda_static_fusion":
                temporal = self.depthanything.head(
                    features,
                    patch_h,
                    patch_w,
                    T,
                )
                depth_features_resized = torch.cat(
                    [temporal, spatial],
                    dim=1,
                )
            else:
                depth_features_resized = spatial
        else:
            depth_features_resized = self.depthanything(
                resized_input
            ).contiguous()
        if self.depth_backend == "vda_base":
            depth_features_resized = (
                self.depthanything.head.scratch.output_conv2[:2](
                    depth_features_resized
                )
            )

        # Resize depth features back to the original resolution
        depth_features = F.interpolate(
            depth_features_resized,
            size=(orig_h, orig_w),
            mode='bilinear',
            align_corners=False
        )

        if self.depth_backend == "vda_wide":
            from stereoanyvideo.models.core.cut3r_features import (
                cut3r_geometry,
                spatially_match_vda,
            )

            geometry = cut3r_geometry(orig_h, orig_w)
            depth_features, valid = spatially_match_vda(
                depth_features,
                geometry,
            )
            from stereoanyvideo.models.core.cut3r_features import (
                attachment_valid_mask,
            )

            self.last_valid_mask = attachment_valid_mask(valid[:1]).detach()
            depth_features = depth_features.repeat(1, 4, 1, 1)

        # Apply convolution to the depth features
        depth_features = self.conv(depth_features).unflatten(0, (B, T))

        return depth_features
