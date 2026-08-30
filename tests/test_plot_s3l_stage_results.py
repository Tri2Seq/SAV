import numpy as np

from figures.plot_s3l_stage_results import relative_to_stage1


def test_relative_to_stage1_respects_metric_direction() -> None:
    assert np.allclose(relative_to_stage1([10.0, 8.0, 6.0], True), [100.0, 120.0, 140.0])
    assert np.allclose(relative_to_stage1([0.5, 0.55, 0.6], False), [100.0, 110.0, 120.0])
