"""Minimal LoRA support for the Video-Depth-Anything attention layers."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        self.scale = alpha / rank
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.base(inputs) + self.up(self.down(inputs)) * self.scale


def _is_vda_attention(name: str) -> bool:
    spatial = (
        name.startswith("pretrained.blocks.")
        and (name.endswith(".attn.qkv") or name.endswith(".attn.proj"))
    )
    temporal = (
        "head.motion_modules." in name
        and ".temporal_transformer." in name
        and (
            name.endswith(".to_q")
            or name.endswith(".to_k")
            or name.endswith(".to_v")
            or name.endswith(".to_out.0")
        )
    )
    return spatial or temporal


def inject_vda_attention_lora(
    module: nn.Module,
    rank: int,
    alpha: float,
) -> list[str]:
    replacements = [
        (name, child)
        for name, child in module.named_modules()
        if isinstance(child, nn.Linear) and _is_vda_attention(name)
    ]
    for name, child in replacements:
        parent_name, _, child_name = name.rpartition(".")
        parent = module.get_submodule(parent_name)
        parent._modules[child_name] = LoRALinear(child, rank=rank, alpha=alpha)
    return [name for name, _ in replacements]


def apply_endodav_ssb(module: nn.Module, checkpoint: str) -> list[str]:
    """Fold EndoDAV's released multiplicative MLP adapters into VDA."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    adapted = []
    with torch.no_grad():
        for block_index in range(len(module.pretrained.blocks)):
            for projection in ("fc1", "fc2"):
                name = f"pretrained.blocks.{block_index}.mlp.{projection}"
                linear = module.get_submodule(name)
                input_scale = state[f"{name}.lora_A"].reshape(-1)
                output_scale = state[f"{name}.lora_B"].reshape(-1)
                if input_scale.numel() != linear.in_features:
                    raise ValueError(f"EndoDAV input scale does not match {name}")
                if output_scale.numel() != linear.out_features:
                    raise ValueError(f"EndoDAV output scale does not match {name}")
                multiplier = output_scale[:, None] * input_scale[None, :]
                linear.weight.mul_(multiplier.to(linear.weight))
                adapted.append(name)
    return adapted
