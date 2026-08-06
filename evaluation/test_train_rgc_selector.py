import torch

from train_rgc_selector import RGC, labels_and_weights


def synthetic_batch() -> dict[str, torch.Tensor]:
    frames, candidates, height, width = 3, 4, 4, 5
    disparity = torch.stack(
        [torch.full((frames, height, width), float(value))
         for value in (10, 18, 26, 34)], dim=1
    )
    zeros = torch.zeros(frames - 1, height, width)
    return {
        "candidates_native_px": disparity,
        "candidate_valid": torch.ones_like(disparity, dtype=torch.bool),
        "observation_energy": torch.randn_like(disparity),
        "target_native_px": torch.full((frames, height, width), 18.0),
        "target_valid": torch.ones(frames, height, width, dtype=torch.bool),
        "transported_candidate_native_px": disparity[:-1].clone(),
        "transport_valid": torch.ones_like(disparity[:-1], dtype=torch.bool),
        "left_match_score": torch.ones_like(zeros),
        "right_match_score": torch.ones_like(disparity[:-1]),
        "left_dx_cells": zeros.clone(),
        "left_dy_cells": zeros.clone(),
        "backward_transported_candidate_native_px": disparity[1:].clone(),
        "backward_transport_valid": torch.ones_like(disparity[:-1], dtype=torch.bool),
        "backward_left_match_score": torch.ones_like(zeros),
        "backward_right_match_score": torch.ones_like(disparity[:-1]),
        "backward_left_dx_cells": zeros.clone(),
        "backward_left_dy_cells": zeros.clone(),
    }


def test_all_inference_modes_have_candidate_shape_and_gradients():
    batch = synthetic_batch()
    model = RGC()
    for mode in ("node", "forward", "bidirectional", "shuffled"):
        logits = model(batch, mode)
        assert logits.shape == batch["candidates_native_px"].shape
        assert torch.isfinite(logits).all()
    model(batch, "bidirectional").sum().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_label_keeps_anchor_without_material_improvement():
    batch = synthetic_batch()
    labels, weights, valid = labels_and_weights(batch, margin=9.0)
    assert torch.all(labels == 0)
    assert torch.all(weights[valid] == 1)


def test_label_switches_to_best_material_counterfactual():
    batch = synthetic_batch()
    labels, _, _ = labels_and_weights(batch, margin=1.0)
    assert torch.all(labels == 1)
