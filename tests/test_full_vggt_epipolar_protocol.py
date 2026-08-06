import torch
import torch.nn.functional as F

from stereoanyvideo.evaluation.probe_full_vggt_epipolar import (
    EPSILON,
    FEATURE_SIZE,
    OFFSETS,
    ranking_credits,
    score_candidates,
    scorer_geometry,
)


def test_geometry_uses_frozen_disparity_sign_and_common_bounds():
    disparity = torch.full((1, 256, 320), 8.0)
    valid = torch.ones_like(disparity, dtype=torch.bool)
    grid, mask = scorer_geometry(disparity, valid, torch.device("cpu"))
    candidate_x = (grid[..., 0] + 1) * (FEATURE_SIZE[1] - 1) / 2

    assert torch.allclose(candidate_x[0, OFFSETS.index(0), 0, 10], torch.tensor(8.0))
    assert not mask[0, 0, 0]
    assert mask[0, 0, 3]


def test_ranking_ties_have_frozen_fractional_credit():
    scores = torch.tensor(
        [
            [[[0.0]], [[1.0]], [[1.0]], [[1.0]], [[0.0]], [[0.0]], [[0.0]]],
            [[[2.0]], [[2.0]], [[1.0]], [[1.0]], [[0.0]], [[0.0]], [[0.0]]],
        ]
    )
    top1, top2 = ranking_credits(scores)

    assert torch.allclose(top1[:, 0, 0], torch.tensor([1 / 3, 0.0]))
    assert torch.allclose(top2[:, 0, 0], torch.tensor([2 / 3, 0.0]))


def test_sample_then_normalize_is_strict_cosine():
    left = torch.zeros(1, 32, 64, 80)
    right = torch.zeros_like(left)
    left[:, 0] = 1
    right[:, 0, :, ::2] = 1
    right[:, 1, :, 1::2] = 1

    grid = torch.zeros(1, len(OFFSETS), 64, 80, 2)
    grid[..., 0] = 2 * 0.5 / 79 - 1
    y = torch.arange(64).view(1, 1, 64, 1)
    grid[..., 1] = 2 * y / 63 - 1
    mask = torch.ones(1, 64, 80, dtype=torch.bool)
    result = score_candidates(left, right, grid, mask)

    sampled_raw = F.grid_sample(
        right, grid[:, 0], align_corners=True
    )
    expected = F.normalize(sampled_raw, dim=1, eps=EPSILON)[:, 0].mean()
    assert torch.isclose(expected, torch.tensor(2**-0.5))
    assert result["pairwise_pct"] == 50.0
