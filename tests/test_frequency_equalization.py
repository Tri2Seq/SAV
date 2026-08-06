import numpy as np
import torch

from stereoanyvideo.evaluation.probe_frequency_equalization_synthetic import (
    blur_video,
    gaussian_kernel,
    select_action,
)


def test_gaussian_kernel_is_fixed_symmetric_and_normalized():
    kernel = gaussian_kernel(1.0)
    assert kernel.dtype == np.float32
    assert len(kernel) == 9
    np.testing.assert_allclose(kernel, kernel[::-1], atol=0)
    np.testing.assert_allclose(kernel.sum(), 1.0, atol=1e-7)


def test_constant_image_is_preserved_by_reflect_filter():
    image = torch.full((2, 3, 32, 48), 127.0)
    actual = blur_video(image, 1.5)
    torch.testing.assert_close(actual, image, rtol=0, atol=2e-5)


def test_epsilon_tie_uses_frozen_priority():
    scores = {
        "none": 70.00,
        "left-0.5": 70.04,
        "left-1.0": 70.20,
        "left-1.5": 70.18,
        "left-2.0": 60.0,
        "right-0.5": 70.20,
        "right-1.0": 70.20,
        "right-1.5": 60.0,
        "right-2.0": 60.0,
    }
    assert select_action(scores) == ("right", 0.5)
