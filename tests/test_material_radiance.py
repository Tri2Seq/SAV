import torch

from stereoanyvideo.models.core.material_radiance import (
    cross_view_log_residual,
    material_radiance_counterfactual,
)


def render(shuffled: bool = False):
    height, width = 6, 8
    target_left = torch.full((1, 3, height, width), 0.25)
    target_right = torch.full_like(target_left, 0.25)
    source_left = torch.full_like(target_left, 0.25)
    ramp = torch.linspace(0.3, 0.8, width).view(1, 1, 1, width)
    source_right = ramp.expand_as(target_left).clone()
    disparity = torch.ones(1, height, width)
    valid = torch.ones_like(disparity, dtype=torch.bool)
    flow = torch.zeros(1, 2, height, width)
    counterfactual, metadata = material_radiance_counterfactual(
        target_left,
        target_right,
        source_left,
        source_right,
        disparity,
        disparity,
        valid,
        valid,
        flow,
        flow,
        shuffled=shuffled,
    )
    return (
        target_left,
        source_left,
        source_right,
        disparity,
        counterfactual,
        metadata,
    )


def test_correct_counterfactual_moves_source_residual():
    (
        target_left,
        source_left,
        source_right,
        disparity,
        counterfactual,
        metadata,
    ) = render()
    source_residual, _ = cross_view_log_residual(
        source_left, source_right, disparity
    )
    rendered_residual, _ = cross_view_log_residual(
        target_left, counterfactual, disparity
    )
    support = metadata["left_support"]
    assert torch.allclose(
        rendered_residual.permute(0, 2, 3, 1)[support],
        source_residual.permute(0, 2, 3, 1)[support],
        atol=1e-6,
    )


def test_shuffled_counterfactual_preserves_residual_histogram():
    correct = render(shuffled=False)[-1]
    shuffled = render(shuffled=True)[-1]
    support = correct["left_support"]
    correct_values = correct["transported_residual"].permute(0, 2, 3, 1)[
        support
    ]
    shuffled_values = shuffled["transported_residual"].permute(0, 2, 3, 1)[
        support
    ]
    assert torch.allclose(
        torch.sort(correct_values.flatten()).values,
        torch.sort(shuffled_values.flatten()).values,
    )
