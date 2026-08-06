import pytest
import torch

from stereoanyvideo.evaluation.probe_foundation_warmstart import (
    make_flow_init,
    quarter_flow,
    right_x_coordinate,
    window_metrics,
)


def test_flow_initializer_uses_channel_cat():
    disparity = torch.arange(2 * 8 * 10).reshape(2, 1, 8, 10).float()
    flow = make_flow_init(disparity)

    assert flow.shape == (2, 2, 8, 10)
    assert torch.equal(flow[:, :1], disparity)
    assert torch.count_nonzero(flow[:, 1:]) == 0


def test_quarter_flow_has_frozen_scale_and_sign():
    disparity = torch.full((1, 1, 256, 320), 8.0)
    flow = make_flow_init(disparity)
    quarter = quarter_flow(flow)
    left_x = torch.full((1, 64, 80), 10.0)

    assert quarter.shape == (1, 2, 64, 80)
    assert torch.equal(quarter[:, 0], torch.full((1, 64, 80), 2.0))
    assert torch.equal(right_x_coordinate(left_x, flow), left_x - 2)


def test_nonfinite_on_gt_valid_fails_screen():
    target = torch.ones(5, 1, 4, 4)
    predictions = {
        name: target.clone()
        for name in (
            "sav_native",
            "foundation",
            "foundation_to_sav",
            "sav_to_sav",
        )
    }
    predictions["foundation"][0, 0, 0, 0] = float("nan")

    with pytest.raises(RuntimeError, match="nonfinite"):
        window_metrics(predictions, target)


def test_tce_ignores_cross_window_transition_and_uses_gt_mask():
    target = torch.ones(5, 1, 4, 4)
    prediction = target.clone()
    prediction[1] += 1
    branches = {
        name: prediction.clone()
        for name in (
            "sav_native",
            "foundation",
            "foundation_to_sav",
            "sav_to_sav",
        )
    }
    metrics = window_metrics(branches, target)

    assert metrics["sav_native"]["per_transition_tce"] == [1.0, 1.0, 0.0, 0.0]
    assert metrics["sav_native"]["summary"]["tce"] == 0.5

