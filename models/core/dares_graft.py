"""Exact DARES LoRA task-vector graft for the VDA-S spatial backbone."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

import torch


DIM = 384
LAYERS = 12
IDENTITY_ASSIGNMENT = tuple(range(LAYERS))
GROUP_CYCLE_ASSIGNMENT = (1, 2, 0, 4, 5, 3, 7, 8, 6, 10, 11, 9)
EXPECTED_DARES_KEYS = 335
EXPECTED_DARES_INVENTORY_SHA256 = (
    "ce3823d71bcff8ca937d0bcde91355258681288b3db9eda5f22927bfe2bad428"
)


def tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


def inventory_sha256(state: Mapping[str, torch.Tensor]) -> str:
    inventory = [
        {
            "key": key,
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
        for key, value in state.items()
    ]
    payload = json.dumps(
        inventory, sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def validate_dares_inventory(state: Mapping[str, torch.Tensor]) -> None:
    if len(state) != EXPECTED_DARES_KEYS:
        raise RuntimeError(
            f"Expected {EXPECTED_DARES_KEYS} DARES tensors, got {len(state)}"
        )
    actual = inventory_sha256(state)
    if actual != EXPECTED_DARES_INVENTORY_SHA256:
        raise RuntimeError(f"Unexpected DARES inventory: {actual}")
    expected_lora_keys = set()
    for layer in range(LAYERS):
        for projection in ("query", "value"):
            prefix = (
                f"backbone.encoder.layer.{layer}."
                f"attention.attention.{projection}"
            )
            expected_lora_keys.update(
                {
                    f"{prefix}.linear_a.weight",
                    f"{prefix}.linear_b.weight",
                }
            )
    present = expected_lora_keys.intersection(state)
    if present != expected_lora_keys:
        missing = sorted(expected_lora_keys - present)
        raise RuntimeError(f"Missing DARES LoRA tensors: {missing}")


def lora_keys(layer: int, projection: str) -> tuple[str, str]:
    if layer not in range(LAYERS):
        raise ValueError(f"Invalid DARES layer: {layer}")
    if projection not in ("query", "value"):
        raise ValueError(f"Invalid DARES projection: {projection}")
    prefix = (
        f"backbone.encoder.layer.{layer}."
        f"attention.attention.{projection}"
    )
    return f"{prefix}.linear_a.weight", f"{prefix}.linear_b.weight"


def base_qkv(
    state: Mapping[str, torch.Tensor], layer: int
) -> tuple[torch.Tensor, torch.Tensor]:
    prefix = f"backbone.encoder.layer.{layer}.attention.attention"
    weights = torch.cat(
        (
            state[f"{prefix}.query.w.weight"],
            state[f"{prefix}.key.weight"],
            state[f"{prefix}.value.w.weight"],
        )
    )
    biases = torch.cat(
        (
            state[f"{prefix}.query.w.bias"],
            state[f"{prefix}.key.bias"],
            state[f"{prefix}.value.w.bias"],
        )
    )
    return weights, biases


def base_mapping_records(
    backbone: torch.nn.Module, state: Mapping[str, torch.Tensor]
) -> list[dict[str, Any]]:
    """Audit the 175 one-to-one logical DINOv2-S base mappings."""

    mappings: list[tuple[str, str, torch.Tensor, torch.Tensor]] = []

    def add(
        source_key: str,
        target_key: str,
        source: torch.Tensor | None = None,
        target: torch.Tensor | None = None,
    ) -> None:
        source = state[source_key] if source is None else source
        if target is None:
            current: Any = backbone
            for part in target_key.split("."):
                current = (
                    current[int(part)]
                    if part.isdigit()
                    else getattr(current, part)
                )
            target = current
        target = target.detach().cpu()
        source = source.detach().cpu().reshape_as(target)
        mappings.append((source_key, target_key, source, target))

    add("backbone.embeddings.cls_token", "cls_token")
    add("backbone.embeddings.mask_token", "mask_token")
    add("backbone.embeddings.position_embeddings", "pos_embed")
    add(
        "backbone.embeddings.patch_embeddings.projection.weight",
        "patch_embed.proj.weight",
    )
    add(
        "backbone.embeddings.patch_embeddings.projection.bias",
        "patch_embed.proj.bias",
    )
    simple = (
        ("norm1.weight", "norm1.weight"),
        ("norm1.bias", "norm1.bias"),
        ("attention.output.dense.weight", "attn.proj.weight"),
        ("attention.output.dense.bias", "attn.proj.bias"),
        ("layer_scale1.lambda1", "ls1.gamma"),
        ("norm2.weight", "norm2.weight"),
        ("norm2.bias", "norm2.bias"),
        ("mlp.fc1.weight", "mlp.fc1.weight"),
        ("mlp.fc1.bias", "mlp.fc1.bias"),
        ("mlp.fc2.weight", "mlp.fc2.weight"),
        ("mlp.fc2.bias", "mlp.fc2.bias"),
        ("layer_scale2.lambda1", "ls2.gamma"),
    )
    for layer in range(LAYERS):
        source_prefix = f"backbone.encoder.layer.{layer}."
        target_prefix = f"blocks.{layer}."
        for source_suffix, target_suffix in simple:
            add(
                source_prefix + source_suffix,
                target_prefix + target_suffix,
            )
        qkv_weight, qkv_bias = base_qkv(state, layer)
        add(
            source_prefix + "attention.attention.[query,key,value].weight",
            target_prefix + "attn.qkv.weight",
            qkv_weight,
            backbone.blocks[layer].attn.qkv.weight,
        )
        add(
            source_prefix + "attention.attention.[query,key,value].bias",
            target_prefix + "attn.qkv.bias",
            qkv_bias,
            backbone.blocks[layer].attn.qkv.bias,
        )
    add("backbone.layernorm.weight", "norm.weight")
    add("backbone.layernorm.bias", "norm.bias")
    if len(mappings) != 175:
        raise RuntimeError(f"Expected 175 base mappings, got {len(mappings)}")

    records = []
    for source_key, target_key, source, target in mappings:
        max_abs = float((source - target).abs().max())
        if max_abs != 0.0:
            raise RuntimeError(
                f"DARES/VDA base mismatch: {source_key} -> {target_key}"
            )
        records.append(
            {
                "source_key": source_key,
                "target_key": target_key,
                "shape": list(target.shape),
                "dtype": str(target.dtype),
                "sha256": tensor_sha256(target),
                "max_abs": max_abs,
            }
        )
    return records


def lora_delta(
    state: Mapping[str, torch.Tensor], layer: int, projection: str
) -> torch.Tensor:
    key_a, key_b = lora_keys(layer, projection)
    value_a = state[key_a]
    value_b = state[key_b]
    if value_a.ndim != 2 or value_b.ndim != 2:
        raise RuntimeError(f"Invalid LoRA rank at layer {layer} {projection}")
    if value_a.shape[1] != DIM or value_b.shape[0] != DIM:
        raise RuntimeError(
            f"Invalid LoRA shape at layer {layer} {projection}: "
            f"{tuple(value_a.shape)}, {tuple(value_b.shape)}"
        )
    if value_b.shape[1] != value_a.shape[0]:
        raise RuntimeError(f"LoRA rank mismatch at layer {layer} {projection}")
    delta = value_b @ value_a
    if delta.shape != (DIM, DIM) or not torch.isfinite(delta).all():
        raise RuntimeError(f"Invalid LoRA delta at layer {layer} {projection}")
    if torch.count_nonzero(delta) == 0:
        raise RuntimeError(f"Zero LoRA delta at layer {layer} {projection}")
    return delta


def validate_assignment(assignment: Sequence[int]) -> tuple[int, ...]:
    assignment = tuple(int(value) for value in assignment)
    if len(assignment) != LAYERS or sorted(assignment) != list(range(LAYERS)):
        raise ValueError(f"Assignment must permute 0..11, got {assignment}")
    return assignment


def parameter_buffer_hashes(model: torch.nn.Module) -> dict[str, str]:
    values: dict[str, torch.Tensor] = {}
    for name, value in model.named_parameters():
        values[f"parameter:{name}"] = value
    for name, value in model.named_buffers():
        key = f"buffer:{name}"
        if key in values:
            raise RuntimeError(f"Duplicate model tensor name: {key}")
        values[key] = value
    return {name: tensor_sha256(value) for name, value in values.items()}


def target_qkv_name(layer: int) -> str:
    return (
        "depthnet.depthanything.pretrained."
        f"blocks.{layer}.attn.qkv.weight"
    )


def apply_dares_graft(
    model: torch.nn.Module,
    state: Mapping[str, torch.Tensor],
    assignment: Sequence[int] = IDENTITY_ASSIGNMENT,
    *,
    scale: float = 1.0,
) -> list[dict[str, Any]]:
    """Merge target layer ``l`` from source LoRA layer ``assignment[l]``."""

    if getattr(model, "_dares_graft_applied", False):
        raise RuntimeError("DARES graft may only be applied once")
    if scale not in (0.0, 1.0):
        raise ValueError("The frozen protocol only permits scale 0 or 1")
    validate_dares_inventory(state)
    assignment = validate_assignment(assignment)
    backbone = model.depthnet.depthanything.pretrained
    if len(backbone.blocks) != LAYERS:
        raise RuntimeError(f"Expected {LAYERS} VDA blocks")

    records = []
    with torch.no_grad():
        for target_layer, source_layer in enumerate(assignment):
            qkv = backbone.blocks[target_layer].attn.qkv
            if qkv.weight.shape != (3 * DIM, DIM):
                raise RuntimeError(
                    f"Unexpected VDA QKV shape: {tuple(qkv.weight.shape)}"
                )
            base_weight, base_bias = base_qkv(state, target_layer)
            if not torch.equal(qkv.weight.detach().cpu(), base_weight):
                raise RuntimeError(
                    f"VDA block {target_layer} is not the pristine DARES base"
                )
            if not torch.equal(qkv.bias.detach().cpu(), base_bias):
                raise RuntimeError(
                    f"VDA block {target_layer} bias is not the DARES base"
                )
            query = lora_delta(state, source_layer, "query").to(
                device=qkv.weight.device, dtype=qkv.weight.dtype
            )
            value = lora_delta(state, source_layer, "value").to(
                device=qkv.weight.device, dtype=qkv.weight.dtype
            )
            qkv.weight[:DIM].add_(query, alpha=scale)
            qkv.weight[2 * DIM :].add_(value, alpha=scale)
            records.append(
                {
                    "target_layer": target_layer,
                    "source_layer": source_layer,
                    "query_delta_sha256": tensor_sha256(query),
                    "value_delta_sha256": tensor_sha256(value),
                    "query_delta_fro": float(query.float().norm()),
                    "value_delta_fro": float(value.float().norm()),
                }
            )
    model._dares_graft_applied = True
    return records


def token_equivalence_error(
    state: Mapping[str, torch.Tensor],
    layer: int,
    projection: str,
    tokens: torch.Tensor,
) -> float:
    prefix = (
        f"backbone.encoder.layer.{layer}."
        f"attention.attention.{projection}"
    )
    base = state[f"{prefix}.w.weight"]
    bias = state[f"{prefix}.w.bias"]
    key_a, key_b = lora_keys(layer, projection)
    value_a = state[key_a]
    value_b = state[key_b]
    reference = torch.nn.functional.linear(tokens, base, bias)
    reference += torch.nn.functional.linear(
        torch.nn.functional.linear(tokens, value_a), value_b
    )
    merged = torch.nn.functional.linear(tokens, base + value_b @ value_a, bias)
    return float((reference - merged).abs().max())
