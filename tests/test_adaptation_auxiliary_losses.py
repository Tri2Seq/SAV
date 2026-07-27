import torch

from stereoanyvideo.train_scared_adaptation import (
    auxiliary_predictions,
    centered_weighted_loss,
    normalized_masked_weights,
    spatial_curvature_loss,
    spatial_gradient_loss,
    stereo_discrepancy_at_target,
    temporal_increment_loss,
)


def test_temporal_increment_loss_is_zero_for_constant_bias():
    target = torch.tensor([[[[1.0]], [[3.0]], [[2.0]]]])
    prediction = target + 4.0
    valid = torch.ones_like(target, dtype=torch.bool)
    assert temporal_increment_loss(prediction, target, valid) == 0


def test_auxiliary_scope_selects_final_or_all_iterations():
    predictions = [torch.tensor(float(index)) for index in range(3)]
    assert auxiliary_predictions(predictions, "final") == predictions[-1:]
    assert auxiliary_predictions(predictions, "all") == predictions


def test_log_temporal_increment_ignores_global_scale():
    target = torch.tensor([[[[2.0]], [[4.0]], [[8.0]]]])
    prediction = target * 3.0
    valid = torch.ones_like(target, dtype=torch.bool)
    assert temporal_increment_loss(
        prediction, target, valid, mode="log_disparity"
    ) < 1e-6


def test_temporal_trim_removes_large_target_jump():
    target = torch.tensor([[[[1.0]], [[2.0]], [[102.0]]]])
    prediction = torch.tensor([[[[1.0]], [[2.0]], [[2.0]]]])
    valid = torch.ones_like(target, dtype=torch.bool)
    assert temporal_increment_loss(
        prediction, target, valid, trim_quantile=0.5
    ) == 0


def test_normalized_weights_have_unit_valid_mean():
    signal = torch.tensor([[[[1.0, 2.0, 8.0]]]])
    valid = torch.ones_like(signal, dtype=torch.bool)
    weights = normalized_masked_weights(signal, valid)
    torch.testing.assert_close(weights[valid].mean(), torch.tensor(1.0))
    assert centered_weighted_loss(torch.ones_like(signal), weights, valid).abs() < 1e-6


def test_stereo_discrepancy_uses_gt_horizontal_warp():
    images = torch.zeros(1, 1, 2, 3, 2, 4)
    ramp = torch.arange(4).view(1, 1, 1, 1, 4).expand(1, 1, 3, 2, 4)
    images[:, :, 0] = ramp
    images[:, :, 1, :, :, :-1] = ramp[:, :, :, :, 1:]
    disparity = torch.ones(1, 1, 2, 4)
    discrepancy = stereo_discrepancy_at_target(images, disparity)
    torch.testing.assert_close(discrepancy[:, :, :, 1:], torch.zeros(1, 1, 2, 3))


def test_spatial_gradient_loss_ignores_disparity_offset():
    target = torch.arange(12.0).view(1, 1, 3, 4)
    prediction = target + 7.0
    valid = torch.ones_like(target, dtype=torch.bool)
    assert spatial_gradient_loss(prediction, target, valid) == 0


def test_multiscale_log_gradient_ignores_disparity_scale():
    target = torch.arange(1.0, 13.0).view(1, 1, 3, 4)
    prediction = target * 3.0
    valid = torch.ones_like(target, dtype=torch.bool)
    assert spatial_gradient_loss(
        prediction,
        target,
        valid,
        mode="log_disparity",
        scales=(1, 2),
    ) < 1e-6


def test_curvature_ignores_affine_disparity_plane():
    target = torch.arange(12.0).view(1, 1, 3, 4)
    prediction = target * 2.0 + 7.0
    valid = torch.ones_like(target, dtype=torch.bool)
    assert spatial_curvature_loss(prediction, target, valid) == 0
