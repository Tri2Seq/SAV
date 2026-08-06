import torch

from stereoanyvideo.models.core.cut3r_features import (
    attachment_valid_mask,
    cut3r_geometry,
    spatially_match_vda,
    widened_attachment,
)


def test_cut3r_geometry_matches_official_integer_crop():
    geometry = cut3r_geometry(192, 320)

    assert (geometry.resized_height, geometry.resized_width) == (307, 512)
    assert (geometry.x0, geometry.y0, geometry.x1, geometry.y1) == (
        0,
        1,
        512,
        305,
    )


def test_spatial_round_trip_preserves_coordinate_ramps_in_valid_roi():
    height, width = 192, 320
    geometry = cut3r_geometry(height, width)
    y, x = torch.meshgrid(
        torch.arange(height, dtype=torch.float64),
        torch.arange(width, dtype=torch.float64),
        indexing="ij",
    )
    ramps = torch.stack((x, y)).unsqueeze(0)

    mapped, valid = spatially_match_vda(ramps, geometry)
    error = (mapped - ramps).abs()[valid.expand_as(mapped)]

    assert error.max() < 1e-8
    attachment_mask = attachment_valid_mask(valid)
    assert attachment_mask.shape == (1, 1, height // 4, width // 4)
    assert attachment_mask.any()


def test_widened_attachment_is_function_equivalent_and_independent():
    torch.manual_seed(0)
    native = torch.nn.Conv2d(32, 32, kernel_size=4, stride=4).double()
    wide_a = widened_attachment(native).double()
    wide_b = widened_attachment(native).double()
    features = torch.randn(2, 32, 32, 48, dtype=torch.float64)

    expected = native(features)
    actual = wide_a(features.repeat(1, 4, 1, 1))

    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    assert wide_a.weight.data_ptr() != wide_b.weight.data_ptr()
    assert wide_a.bias.data_ptr() != wide_b.bias.data_ptr()
