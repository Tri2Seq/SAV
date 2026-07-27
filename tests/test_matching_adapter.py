import torch

from stereoanyvideo.models.core.matching_adapter import (
    LinearMatchingAdapter,
    center_candidate_evidence,
)
from stereoanyvideo.models.core.corr import AAPC
from stereoanyvideo.models.core.surface_radiance import (
    forward_warp_surface_field,
    surface_coupled_radiance,
)


def test_matching_adapter_is_exact_identity_at_initialization():
    adapter = LinearMatchingAdapter(channels=8, rank=2)
    features = torch.randn(2, 8, 3, 5)

    output = adapter(features)

    torch.testing.assert_close(output, features, rtol=0, atol=0)


def test_materialized_projection_matches_factorized_adapter():
    adapter = LinearMatchingAdapter(channels=8, rank=2)
    with torch.no_grad():
        adapter.up.weight.normal_()
    features = torch.randn(2, 8, 3, 5)

    factorized = adapter(features)
    materialized = torch.nn.functional.conv2d(
        features,
        adapter.materialized_weight(),
    )

    torch.testing.assert_close(factorized, materialized)


def test_center_candidate_evidence_reads_a_zero_rows():
    correlation = torch.arange(4 * 81, dtype=torch.float32).view(1, -1, 1, 1)

    evidence = center_candidate_evidence(correlation)

    expected = torch.stack(
        [
            correlation[:, group * 81 + 36 : group * 81 + 45]
            for group in range(4)
        ]
    ).mean(dim=0)
    torch.testing.assert_close(evidence, expected)


def test_initial_gradient_reaches_up_before_down():
    adapter = LinearMatchingAdapter(channels=8, rank=2)
    loss = adapter(torch.randn(2, 8, 3, 5)).square().mean()

    loss.backward()

    assert adapter.up.weight.grad is not None
    assert torch.count_nonzero(adapter.up.weight.grad) > 0
    assert adapter.down.weight.grad is not None
    assert torch.count_nonzero(adapter.down.weight.grad) == 0


def test_down_gradient_activates_after_one_up_update():
    adapter = LinearMatchingAdapter(channels=8, rank=2)
    optimizer = torch.optim.SGD(adapter.parameters(), lr=0.1)
    features = torch.randn(2, 8, 3, 5)
    adapter(features).square().mean().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    adapter(features).square().mean().backward()

    assert adapter.down.weight.grad is not None
    assert torch.count_nonzero(adapter.down.weight.grad) > 0


def test_candidate_sign_matches_aapc_sampler():
    left = torch.zeros(1, 4, 1, 21)
    right = torch.zeros_like(left)
    left[:, :, :, 10] = 1
    right[:, :, :, 8] = 1
    anchor = torch.zeros(1, 2, 1, 21)
    anchor[:, 0] = 3

    correlation = AAPC(left, right).correlation(
        left,
        right,
        anchor,
        small_patch=False,
    )
    evidence = center_candidate_evidence(correlation)

    # Ground-truth disparity is 2 and the sampler anchor is 3, so
    # epsilon = anchor - disparity = +1 and b*=+1 (candidate index 5).
    assert int(evidence[0, :, 0, 10].argmax()) == 5


def test_surface_field_uses_positive_disparity_to_warp_left():
    field = torch.zeros(1, 1, 1, 12)
    field[..., 8] = 3
    disparity = torch.full((1, 1, 12), 2.0)

    warped, visible = forward_warp_surface_field(field, disparity)

    assert float(warped[..., 6]) == 3
    assert bool(visible[..., 6])


def test_surface_radiance_is_reproducible_and_shape_preserving():
    images = torch.full((1, 3, 2, 3, 16, 24), 100.0)
    disparity = torch.full((1, 3, 16, 24), 2.0)

    first, first_visible = surface_coupled_radiance(
        images,
        disparity,
        strength=0.2,
        seed=7,
    )
    second, second_visible = surface_coupled_radiance(
        images,
        disparity,
        strength=0.2,
        seed=7,
    )

    assert first.shape == images.shape
    assert first_visible.shape == disparity.shape
    torch.testing.assert_close(first, second)
    torch.testing.assert_close(first_visible, second_visible)
    assert not torch.equal(first[:, :, 0], first[:, :, 1])


def test_surface_radiance_ablations_change_the_right_environment():
    images = torch.full((1, 2, 2, 3, 16, 24), 100.0)
    disparity = torch.full((1, 2, 16, 24), 2.0)

    shared, _ = surface_coupled_radiance(
        images, disparity, strength=0.2, seed=7, mode="shared"
    )
    shuffled, _ = surface_coupled_radiance(
        images, disparity, strength=0.2, seed=7, mode="shuffled"
    )

    assert not torch.equal(shared[:, :, 1], shuffled[:, :, 1])
