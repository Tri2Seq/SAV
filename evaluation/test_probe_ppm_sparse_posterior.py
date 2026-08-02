import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_ppm_sparse_posterior import sparse_modes


def profile_modes(profile, topk=4, max_disparity=4.0, nms_radius=2):
    right = torch.tensor(profile, dtype=torch.float32)[None, None, None]
    left = torch.ones_like(right)
    return sparse_modes(left, right, topk, max_disparity, nms_radius)


def test_interior_parabola_keeps_subpixel_peak_finite():
    modes, weights, valid = profile_modes([0.0, 1.0, 4.0, 1.0, 0.0])
    assert valid[0, 0, 0, 4]
    assert torch.isclose(modes[0, 0, 0, 4], torch.tensor(2.0))
    assert torch.isfinite(weights[0, 0, 0, 4])


def test_off_center_parabola_raises_fitted_peak_value():
    modes, weights, valid = profile_modes(
        [-1.0625, 2.4375, 3.9375, 3.4375, 0.9375]
    )
    assert valid[0, 0, 0, 4]
    assert torch.isclose(modes[0, 0, 0, 4], torch.tensor(1.75))
    assert torch.isclose(weights[0, 0, 0, 4], torch.tensor(4.0))


def test_boundary_peak_does_not_extrapolate():
    modes, _, valid = profile_modes([4.0, 1.0, 0.0, 0.0, 0.0])
    assert valid[0, 0, 0, 4]
    assert torch.isclose(modes[0, 0, 0, 4], torch.tensor(4.0))


def test_unsupported_topk_slots_remain_invalid():
    _, _, valid = profile_modes(
        [1.0, 1.0, 1.0, 1.0, 1.0], max_disparity=0.0
    )
    assert valid[:, 0].all()
    assert not valid[:, 1:].any()
