from __future__ import annotations

import torch


def apply_vda_ac_head(
    model: torch.nn.Module,
    checkpoint: dict[str, torch.Tensor],
) -> tuple[str, ...]:
    source = {
        key.removeprefix("depth_head."): value
        for key, value in checkpoint.items()
        if key.startswith("depth_head.")
    }
    target = model.depthnet.depthanything.head
    target_state = target.state_dict()
    if set(source) - set(target_state):
        raise KeyError("DepthAnything-AC head is incompatible with VDA")
    for key, value in source.items():
        if value.shape != target_state[key].shape:
            raise ValueError(
                f"Shape mismatch for {key}: {value.shape} != "
                f"{target_state[key].shape}"
            )
        target_state[key] = value
    target.load_state_dict(target_state, strict=True)
    return tuple(sorted(source))
