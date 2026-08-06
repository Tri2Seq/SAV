from typing import ClassVar
from pathlib import Path

import torch
import torch.nn.functional as F
from pytorch3d.implicitron.tools.config import Configurable
from stereoanyvideo.models.core.lora import inject_vda_attention_lora
from stereoanyvideo.models.core.stereoanyvideo import StereoAnyVideo


class StereoAnyVideoModel(Configurable, torch.nn.Module):

    MODEL_CONFIG_NAME: ClassVar[str] = "StereoAnyVideoModel"
    model_weights: str = "./checkpoints/StereoAnyVideo_MIX.pth"
    vda_lora_rank: int = 0
    vda_lora_alpha: float = 16.0
    correlation_adapter_rank: int = 0
    correlation_adapter_scale: float = 1.0
    dichromatic_correlation: bool = False
    normalized_correlation: bool = False
    raw_correlation_gain: bool = False
    igev_geometry_checkpoint: str = ""
    openstereo_root: str = (
        "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/OpenStereo"
    )
    radiometric_transport_gate: bool = False
    candidate_radiometric_transport: bool = False
    depth_backbone: str = "vda"
    vda_base_checkpoint: str = (
        "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/weights/"
        "video_depth_anything/video_depth_anything_vitb.pth"
    )
    vda_static_checkpoint: str = (
        "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/weights/"
        "depth_anything_v2_vits.pth"
    )
    streamvggt_state_mode: str = "ordered"
    streamvggt_source: str = (
        "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/StreamVGGT"
    )
    streamvggt_checkpoint: str = (
        "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/weights/"
        "streamvggt/model.safetensors"
    )
    cut3r_state_mode: str = "stateful"
    cut3r_source: str = (
        "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/CUT3R"
    )
    cut3r_checkpoint: str = (
        "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/weights/"
        "cut3r/cut3r_512_dpt_4_64.pth"
    )

    def __post_init__(self):
        super().__init__()

        self.mixed_precision = False
        model = StereoAnyVideo(mixed_precision=self.mixed_precision)
        if self.correlation_adapter_rank > 0:
            model.enable_correlation_adapter(
                self.correlation_adapter_rank,
                self.correlation_adapter_scale,
            )
        if self.vda_lora_rank > 0:
            inject_vda_attention_lora(
                model.depthnet.depthanything,
                rank=self.vda_lora_rank,
                alpha=self.vda_lora_alpha,
            )
        if (
            self.dichromatic_correlation
            or self.radiometric_transport_gate
            or self.candidate_radiometric_transport
        ):
            model.enable_dichromatic_correlation(
                transport_gate=self.radiometric_transport_gate,
                candidate_transport=self.candidate_radiometric_transport,
            )
        if self.normalized_correlation:
            model.enable_normalized_correlation()
        if self.raw_correlation_gain:
            model.enable_raw_correlation_gain()
        if self.igev_geometry_checkpoint:
            model.enable_igev_geometry_evidence(
                Path(self.igev_geometry_checkpoint),
                Path(self.openstereo_root),
            )

        if self.depth_backbone == "vda_base":
            model.depthnet.enable_vda_base(Path(self.vda_base_checkpoint))
        elif self.depth_backbone == "vda_static":
            model.depthnet.enable_vda_static(Path(self.vda_static_checkpoint))
        elif self.depth_backbone == "vda_static_fusion":
            model.depthnet.enable_vda_static_fusion(
                Path(self.vda_static_checkpoint)
            )
        elif self.depth_backbone == "vda_wide":
            model.depthnet.enable_vda_wide()
        elif self.depth_backbone == "cut3r":
            model.depthnet.enable_cut3r(
                source_root=Path(self.cut3r_source),
                checkpoint=Path(self.cut3r_checkpoint),
                state_mode=self.cut3r_state_mode,
                device=torch.device("cuda"),
            )

        state_dict = torch.load(self.model_weights, map_location="cpu")
        if "model" in state_dict:
            state_dict = state_dict["model"]
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
            state_dict = {"module." + k: v for k, v in state_dict.items()}
        model.load_state_dict(state_dict, strict=True)
        self.model = model
        self.model.to("cuda")
        self.model.eval()
        if self.depth_backbone == "streamvggt":
            self.model.depthnet.enable_streamvggt(
                source_root=Path(self.streamvggt_source),
                checkpoint=Path(self.streamvggt_checkpoint),
                state_mode=self.streamvggt_state_mode,
                device=torch.device("cuda"),
            )
        elif self.depth_backbone not in (
            "vda",
            "vda_base",
            "vda_static",
            "vda_static_fusion",
            "vda_wide",
            "cut3r",
        ):
            raise ValueError(f"Unknown depth backbone: {self.depth_backbone}")

    def forward(self, batch_dict, iters=20, flow_init=None):

        return self.model.forward_batch_test(
            batch_dict, iters=iters, flow_init=flow_init
        )
