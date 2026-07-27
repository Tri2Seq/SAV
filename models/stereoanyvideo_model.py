from typing import ClassVar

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
    radiometric_transport_gate: bool = False
    candidate_radiometric_transport: bool = False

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

    def forward(self, batch_dict, iters=20, flow_init=None):

        return self.model.forward_batch_test(
            batch_dict, iters=iters, flow_init=flow_init
        )
