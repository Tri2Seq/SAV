import numpy as np

from stereoanyvideo.evaluation.residual_epipolar_geometry import (
    field_comparison,
    fit_vertical_rotation,
    pixel_center_resize_matrix,
    rotation_homography,
    scaled_intrinsic,
    transform_points,
)


def test_pixel_center_resize_matches_align_corners_false_formula():
    transform = pixel_center_resize_matrix(1280, 1024, 320, 256)
    points = np.array([[0.0, 0.0], [1279.0, 1023.0], [639.5, 511.5]])
    actual = transform_points(points, transform)
    expected = (points + 0.5) * 0.25 - 0.5
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_feature_homography_equals_explicit_conjugation():
    intrinsic = np.array(
        [[1035.0, 0.0, 642.0], [0.0, 1035.0, 521.0], [0.0, 0.0, 1.0]]
    )
    canvas_intrinsic = scaled_intrinsic(
        intrinsic, (1280, 1024), (320, 256)
    )
    feature_intrinsic = scaled_intrinsic(
        canvas_intrinsic, (320, 256), (80, 64)
    )
    rotation = np.array([0.001, -0.0005, 0.0002])
    resize = pixel_center_resize_matrix(320, 256, 80, 64)
    canvas_h = rotation_homography(rotation, canvas_intrinsic)
    expected = resize @ canvas_h @ np.linalg.inv(resize)
    actual = rotation_homography(rotation, feature_intrinsic)
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_inverse_pullback_round_trip():
    intrinsic = np.array(
        [[258.75, 0.0, 160.0], [0.0, 258.75, 130.0], [0.0, 0.0, 1.0]]
    )
    homography = rotation_homography(
        np.array([0.002, -0.001, 0.0005]), intrinsic
    )
    points = np.array([[20.0, 20.0], [160.0, 128.0], [300.0, 230.0]])
    nominal = transform_points(points, homography)
    recovered = transform_points(nominal, np.linalg.inv(homography))
    np.testing.assert_allclose(recovered, points, atol=1e-10)


def test_vertical_only_fit_recovers_rotation_with_horizontal_jitter():
    intrinsic = np.array(
        [[258.75, 0.0, 160.0], [0.0, 258.75, 130.0], [0.0, 0.0, 1.0]]
    )
    xs = np.linspace(24.0, 296.0, 40)
    ys = np.linspace(20.0, 236.0, 30)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    left = np.stack((xx.ravel(), yy.ravel()), axis=1)
    expected_rotation = np.array([0.0015, 0.0, -0.0008])
    homography = rotation_homography(expected_rotation, intrinsic)
    observed = transform_points(left, np.linalg.inv(homography))
    observed[:, 0] += np.sin(observed[:, 1] / 17.0)

    fit = fit_vertical_rotation(left, observed, intrinsic)
    comparison = field_comparison(
        expected_rotation,
        fit["rotation"],
        intrinsic,
        320,
        256,
    )
    assert comparison["vector_rmse_pixels"] < 0.02
