from pathlib import Path

import pytest
import torch
import numpy as np

from datasets.scared_s3l import S3LClip, assert_no_excluded_datasets, load_manifest
from losses.s3l_self_supervised import S3LSelfSupervisedLoss
from models.s3l.geometry import warp_source_to_target
from models.s3l.model import S3LDepthModel
from models.s3l.modules import (
    DSCF,
    DisparityDistribution,
    MSSA,
    groupwise_correlation_volume,
    normalized_temporal_volume,
)
from evaluation.evaluate_s3l_reproduction import DepthMetricAccumulator, checkpoint_stage
from evaluation.evaluate_s3l_temporal_metrics import _flow


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("epoch", "expected"),
    (
        (1, (1, "stereo_only")),
        (19, (1, "stereo_only")),
        (20, (2, "stereo_temporal")),
        (29, (2, "stereo_temporal")),
        (30, (3, "monocular_temporal_distilled")),
        (50, (3, "monocular_temporal_distilled")),
    ),
)
def test_checkpoint_stage(epoch: int, expected: tuple[int, str]) -> None:
    assert checkpoint_stage(epoch) == expected


def test_manifest_matches_paper_and_excludes_bad_calibration() -> None:
    manifest = ROOT / "splits" / "s3l_scared_local.json"
    if not manifest.exists():
        pytest.skip("Local resolved SCARED manifest is not present")
    train = load_manifest(manifest, "train")
    test = load_manifest(manifest, "test")
    assert len(train) == 19
    assert sum(clip.frame_count for clip in train) == 17206
    assert len(test) == 8
    assert sum(clip.frame_count for clip in test) == 5907
    assert_no_excluded_datasets([*train, *test])


def test_excluded_dataset_is_rejected() -> None:
    bad = S3LClip(4, 1, 1, Path("."), Path("calibration.json"))
    with pytest.raises(AssertionError):
        assert_no_excluded_datasets([bad])


def test_identity_geometry_warp() -> None:
    source = torch.rand(1, 3, 8, 12)
    depth = torch.ones(1, 1, 8, 12)
    k = torch.tensor([[[10.0, 0.0, 5.5], [0.0, 10.0, 3.5], [0.0, 0.0, 1.0]]])
    transform = torch.eye(4).unsqueeze(0)
    warped, valid = warp_source_to_target(source, depth, k, transform)
    assert torch.allclose(warped, source, atol=1e-5)
    assert valid.all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA autocast regression")
def test_native_batch_geometry_is_finite_under_autocast() -> None:
    source = torch.rand(4, 3, 512, 640, device="cuda")
    depth = torch.linspace(20.0, 170.0, 512 * 640, device="cuda").reshape(1, 1, 512, 640)
    depth = depth.expand(4, -1, -1, -1)
    k = torch.tensor(
        [[[517.5, 0.0, 321.1], [0.0, 517.5, 260.4], [0.0, 0.0, 1.0]]],
        device="cuda",
    ).expand(4, -1, -1)
    transform = torch.eye(4, device="cuda").unsqueeze(0).expand(4, -1, -1)
    with torch.autocast("cuda", dtype=torch.float16):
        warped, valid = warp_source_to_target(source, depth, k, transform)
    assert warped.dtype == torch.float32
    assert torch.isfinite(warped).all()
    assert valid.dtype == source.dtype
    assert valid.float().mean() > 0.99


def test_groupwise_stereo_volume_prefers_zero_shift() -> None:
    feature = torch.randn(1, 8, 6, 10)
    volume = groupwise_correlation_volume(feature, feature, disparities=4, groups=4)
    assert volume.shape == (1, 4, 4, 6, 10)
    assert volume[:, :, 0].mean() > volume[:, :, 1:].mean()


def test_vectorized_stereo_volume_matches_disparity_loop() -> None:
    torch.manual_seed(11)
    left = torch.randn(2, 12, 5, 9, dtype=torch.float64)
    right = torch.randn_like(left)
    disparities = 6
    groups = 3
    group_channels = left.shape[1] // groups
    left_grouped = left.reshape(2, groups, group_channels, 5, 9)
    reference = []
    for disparity in range(disparities):
        if disparity == 0:
            shifted = right
        else:
            shifted = torch.nn.functional.pad(right[..., :-disparity], (disparity, 0))
        shifted = shifted.reshape(2, groups, group_channels, 5, 9)
        reference.append((left_grouped * shifted).mean(dim=2))
    reference = torch.stack(reference, dim=2)
    actual = groupwise_correlation_volume(left, right, disparities, groups)
    assert torch.allclose(actual, reference, atol=1e-12, rtol=1e-12)


def test_vectorized_temporal_volume_matches_disparity_loop() -> None:
    torch.manual_seed(13)
    current = torch.randn(2, 7, 5, 9, dtype=torch.float64)
    previous = torch.randn_like(current)
    disparities = 6
    current_normalized = torch.nn.functional.normalize(current, dim=1, eps=1e-6)
    previous_normalized = torch.nn.functional.normalize(previous, dim=1, eps=1e-6)
    reference = []
    for disparity in range(disparities):
        if disparity == 0:
            shifted = previous_normalized
        else:
            shifted = torch.nn.functional.pad(
                previous_normalized[..., :-disparity], (disparity, 0)
            )
        reference.append((current_normalized * shifted).sum(dim=1, keepdim=True))
    reference = torch.stack(reference, dim=2)
    actual = normalized_temporal_volume(current, previous, disparities)
    assert torch.allclose(actual, reference, atol=1e-12, rtol=1e-12)


def test_dscf_and_mssa_contracts() -> None:
    current = torch.randn(1, 16, 8, 12)
    dscf = DSCF(16, groups=4, disparities=5)
    result = dscf(current, torch.randn_like(current), torch.randn_like(current), torch.randn(1, 16, 4, 6))
    assert result.features.shape == current.shape
    assert result.fused_cost.shape == (1, 4, 5, 8, 12)
    mssa = MSSA(16, hidden_channels=16)
    state = mssa(result.features, current, current, current, None, result.spatial_attention)
    assert state.features.shape == current.shape
    assert state.hidden.shape == current.shape
    stereo_only = dscf(
        current, torch.randn_like(current), torch.randn_like(current),
        torch.randn(1, 16, 4, 6), temporal_enabled=False,
    )
    assert torch.count_nonzero(stereo_only.temporal_cost) == 0
    mono_temporal = dscf(
        current, torch.randn_like(current), torch.randn_like(current),
        torch.randn(1, 16, 4, 6), temporal_enabled=True, stereo_enabled=False,
    )
    assert torch.count_nonzero(mono_temporal.stereo_cost) == 0
    assert torch.count_nonzero(mono_temporal.temporal_cost) > 0
    bypassed = mssa(
        stereo_only.features, current, current, current, None,
        stereo_only.spatial_attention, temporal_enabled=False,
    )
    assert torch.equal(bypassed.features, stereo_only.features)
    assert torch.count_nonzero(bypassed.hidden) == 0


def test_disparity_distribution_is_metric() -> None:
    distribution = DisparityDistribution(2.0, 164.0, 49)
    logits = torch.zeros(2, 49, 4, 6)
    probability, disparity, depth = distribution(logits, torch.tensor([80.0, 160.0]))
    assert torch.allclose(probability.sum(1), torch.ones_like(disparity[:, 0]))
    assert torch.allclose(depth[1], 2.0 * depth[0])
    bins = distribution.bins.flatten()
    ratios = bins[1:] / bins[:-1]
    assert bins[0] == pytest.approx(2.0)
    assert bins[-1] == pytest.approx(164.0)
    assert torch.allclose(ratios, torch.full_like(ratios, ratios[0]), atol=1e-6, rtol=1e-6)


def test_tiny_model_and_three_stage_losses_are_finite() -> None:
    torch.manual_seed(0)
    model = S3LDepthModel(feature_channels=(8, 16, 24), decoder_channels=16, hidden_channels=16, cost_groups=4)
    left = torch.rand(1, 2, 3, 64, 96)
    right = torch.rand_like(left)
    k = torch.tensor([[[80.0, 0.0, 47.5], [0.0, 80.0, 31.5], [0.0, 0.0, 1.0]]])
    fb = torch.tensor([4.0])
    criterion = S3LSelfSupervisedLoss()
    model.set_training_stage(2)
    with torch.no_grad():
        teacher = model(left, right, k, fb)
    for epoch, stage in ((1, 1), (20, 2), (30, 3)):
        model.set_training_stage(stage)
        output = model(left, right, k, fb)
        loss, terms = criterion(
            output, left, right, k, epoch,
            stereo_teacher=teacher if stage >= 2 else None,
            temporal_teacher=teacher if stage == 3 else None,
        )
        assert torch.isfinite(loss)
        assert int(terms["stage"]) == stage
        assert output.stereo_probability.shape == (1, 2, 49, 64, 96)
        assert output.auxiliary_stereo_probability.shape == output.stereo_probability.shape
        expected_terms = {
            1: "stereo_reconstruction",
            2: "temporal_reconstruction",
            3: "monocular_kl",
        }
        assert expected_terms[stage] in terms
        if stage == 1:
            assert not any(parameter.requires_grad for parameter in model.pose.parameters())
        elif stage == 2:
            assert all(parameter.requires_grad for parameter in model.pose.parameters())
            assert not any(parameter.requires_grad for parameter in model.encoder.parameters())
            assert any(parameter.requires_grad for parameter in model.dscf8.parameters())
            assert all(parameter.requires_grad for parameter in model.mono_head.parameters())
        else:
            trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
            assert trainable
            assert not any(name.startswith("encoder.") for name in trainable)
            assert not any(name.startswith("pose.") for name in trainable)
            assert any(name.startswith("dscf8.") for name in trainable)


def test_stage3_monocular_path_is_independent_of_right_image() -> None:
    torch.manual_seed(7)
    model = S3LDepthModel(
        feature_channels=(8, 16, 24), decoder_channels=16,
        hidden_channels=16, cost_groups=4,
    ).eval()
    model.set_training_stage(3)
    left = torch.rand(1, 2, 3, 32, 48)
    right = torch.rand_like(left)
    k = torch.tensor([[[40.0, 0.0, 23.5], [0.0, 40.0, 15.5], [0.0, 0.0, 1.0]]])
    fb = torch.tensor([2.0])
    with torch.no_grad():
        first = model(left, right, k, fb).mono_depth
        second = model(left, torch.rand_like(right), k, fb).mono_depth
    assert torch.equal(first, second)


def test_cross_stage_losses_require_frozen_teacher_outputs() -> None:
    torch.manual_seed(17)
    model = S3LDepthModel(
        feature_channels=(8, 16, 24), decoder_channels=16,
        hidden_channels=16, cost_groups=4,
    ).eval()
    left = torch.rand(1, 2, 3, 32, 48)
    right = torch.rand_like(left)
    k = torch.tensor([[[40.0, 0.0, 23.5], [0.0, 40.0, 15.5], [0.0, 0.0, 1.0]]])
    fb = torch.tensor([2.0])
    criterion = S3LSelfSupervisedLoss()
    model.set_training_stage(2)
    with torch.no_grad():
        temporal_output = model(left, right, k, fb)
    with pytest.raises(ValueError, match="epoch-19 stereo teacher"):
        criterion(temporal_output, left, right, k, epoch=20)
    model.set_training_stage(3)
    with torch.no_grad():
        monocular_output = model(left, right, k, fb)
    with pytest.raises(ValueError, match="epoch-29 temporal teachers"):
        criterion(
            monocular_output, left, right, k, epoch=30,
            stereo_teacher=temporal_output,
        )


def test_streaming_forward_matches_batched_causal_forward() -> None:
    torch.manual_seed(3)
    model = S3LDepthModel(
        feature_channels=(8, 16, 24), decoder_channels=16,
        hidden_channels=16, cost_groups=4,
    ).eval()
    model.set_training_stage(3)
    left = torch.rand(1, 3, 3, 32, 48)
    right = torch.rand_like(left)
    k = torch.tensor([[[40.0, 0.0, 23.5], [0.0, 40.0, 15.5], [0.0, 0.0, 1.0]]])
    fb = torch.tensor([2.0])
    with torch.no_grad():
        batched = model(left, right, k, fb).stereo_depth
        state = None
        streamed = []
        for index in range(left.shape[1]):
            output, state = model.forward_step(left[:, index], right[:, index], k, fb, state)
            streamed.append(output.stereo_depth[:, 0])
    assert torch.allclose(torch.stack(streamed, dim=1), batched, atol=1e-5, rtol=1e-5)


def test_metric_accumulator_and_tvl1_contract() -> None:
    target = torch.tensor([[[[10.0, 20.0], [30.0, 40.0]]]])
    prediction = target + 1.0
    disparity_target = torch.tensor([[[[4.0, 5.0], [6.0, 7.0]]]])
    disparity_prediction = disparity_target + torch.tensor([[[[1.0, 3.0], [1.0, 3.0]]]])
    accumulator = DepthMetricAccumulator()
    accumulator.update(
        prediction, target, torch.ones_like(target, dtype=torch.bool),
        disparity_prediction, disparity_target,
    )
    metrics = accumulator.finalize()
    assert metrics["depth_mae_mm"] == pytest.approx(1.0)
    assert metrics["epe_px"] == pytest.approx(2.0)
    assert metrics["bad2"] == pytest.approx(0.5)
    image = np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8)
    flow = _flow(image, image)
    assert flow.shape == (8, 8, 2)
    assert np.max(np.abs(flow)) < 1e-4
