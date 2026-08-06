"""Geometry helpers for the residual-epipolar Phase-A probe."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def pixel_center_resize_matrix(
    source_width: int,
    source_height: int,
    target_width: int,
    target_height: int,
) -> np.ndarray:
    sx = target_width / source_width
    sy = target_height / source_height
    return np.array(
        [
            [sx, 0.0, 0.5 * sx - 0.5],
            [0.0, sy, 0.5 * sy - 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def scaled_intrinsic(
    intrinsic: np.ndarray,
    source_size: tuple[int, int],
    target_size: tuple[int, int],
) -> np.ndarray:
    source_width, source_height = source_size
    target_width, target_height = target_size
    return pixel_center_resize_matrix(
        source_width,
        source_height,
        target_width,
        target_height,
    ) @ np.asarray(intrinsic, dtype=np.float64)


def rotation_homography(
    rotation_vector: np.ndarray,
    intrinsic: np.ndarray,
) -> np.ndarray:
    rotation = Rotation.from_rotvec(
        np.asarray(rotation_vector, dtype=np.float64)
    ).as_matrix()
    intrinsic = np.asarray(intrinsic, dtype=np.float64)
    return intrinsic @ rotation @ np.linalg.inv(intrinsic)


def transform_points(
    points: np.ndarray,
    homography: np.ndarray,
) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    homogeneous = np.concatenate(
        (points, np.ones((points.shape[0], 1), dtype=np.float64)),
        axis=1,
    )
    mapped = homogeneous @ np.asarray(homography, dtype=np.float64).T
    return mapped[:, :2] / mapped[:, 2:3]


def vertical_residual(
    rotation_vector: np.ndarray,
    left_points: np.ndarray,
    observed_right_points: np.ndarray,
    intrinsic: np.ndarray,
) -> np.ndarray:
    nominal_right = transform_points(
        observed_right_points,
        rotation_homography(rotation_vector, intrinsic),
    )
    return nominal_right[:, 1] - np.asarray(left_points)[:, 1]


def fit_vertical_rotation(
    left_points: np.ndarray,
    observed_right_points: np.ndarray,
    intrinsic: np.ndarray,
    huber_scale: float = 0.5,
) -> dict[str, np.ndarray | float | int | bool]:
    left_points = np.asarray(left_points, dtype=np.float64)
    observed_right_points = np.asarray(
        observed_right_points, dtype=np.float64
    )
    if left_points.shape != observed_right_points.shape:
        raise ValueError("Left and right points must have identical shapes")
    if left_points.ndim != 2 or left_points.shape[1] != 2:
        raise ValueError("Points must have shape [N, 2]")
    if left_points.shape[0] < 32:
        raise ValueError("At least 32 matches are required")

    result = least_squares(
        vertical_residual,
        x0=np.zeros(3, dtype=np.float64),
        args=(left_points, observed_right_points, intrinsic),
        loss="huber",
        f_scale=huber_scale,
        max_nfev=30,
    )
    residual = vertical_residual(
        result.x,
        left_points,
        observed_right_points,
        intrinsic,
    )
    jacobian = result.jac
    information = jacobian.T @ jacobian
    scale = 1.4826 * np.median(
        np.abs(residual - np.median(residual))
    )
    covariance = np.linalg.pinv(information) * max(scale, 1e-6) ** 2
    return {
        "rotation": result.x,
        "covariance": covariance,
        "cost": float(result.cost),
        "residual_median_abs": float(np.median(np.abs(residual))),
        "matches": int(left_points.shape[0]),
        "success": bool(result.success),
    }


def rotation_field(
    rotation_vector: np.ndarray,
    intrinsic: np.ndarray,
    points: np.ndarray,
) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    return transform_points(
        points,
        rotation_homography(rotation_vector, intrinsic),
    ) - points


def field_comparison(
    first_rotation: np.ndarray,
    second_rotation: np.ndarray,
    intrinsic: np.ndarray,
    width: int,
    height: int,
    first_covariance: np.ndarray | None = None,
    second_covariance: np.ndarray | None = None,
) -> dict[str, float]:
    xs = np.linspace(0.0, width - 1.0, 32)
    ys = np.linspace(0.0, height - 1.0, 24)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    points = np.stack((xx.ravel(), yy.ravel()), axis=1)
    first = rotation_field(first_rotation, intrinsic, points)
    second = rotation_field(second_rotation, intrinsic, points)
    difference = first - second
    norms = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    angular_mask = norms > 0.01
    angular = np.nan
    if angular_mask.any():
        cosine = (
            (first[angular_mask] * second[angular_mask]).sum(axis=1)
            / norms[angular_mask]
        )
        angular = float(np.clip(cosine, -1.0, 1.0).mean())

    output = {
        "vector_rmse_pixels": float(
            np.sqrt(np.mean(np.square(difference).sum(axis=1)))
        ),
        "mean_angular_cosine": angular,
        "first_median_magnitude_pixels": float(
            np.median(np.linalg.norm(first, axis=1))
        ),
        "second_median_magnitude_pixels": float(
            np.median(np.linalg.norm(second, axis=1))
        ),
    }
    if first_covariance is not None and second_covariance is not None:
        delta = np.asarray(first_rotation) - np.asarray(second_rotation)
        covariance = (
            np.asarray(first_covariance) + np.asarray(second_covariance)
        )
        output["rotation_mahalanobis_squared"] = float(
            delta @ np.linalg.pinv(covariance) @ delta
        )
    return output


def hierarchical_bootstrap(
    values: dict[str, list[float]],
    draws: int = 10000,
    seed: int = 0,
) -> dict[str, float]:
    names = sorted(values)
    rng = np.random.default_rng(seed)
    samples = np.empty(draws, dtype=np.float64)
    for index in range(draws):
        chosen = rng.choice(names, size=len(names), replace=True)
        sequence_means = []
        for name in chosen:
            blocks = np.asarray(values[name], dtype=np.float64)
            sequence_means.append(
                rng.choice(blocks, size=len(blocks), replace=True).mean()
            )
        samples[index] = np.mean(sequence_means)
    return {
        "mean": float(np.mean([np.mean(values[name]) for name in names])),
        "bootstrap_mean": float(samples.mean()),
        "lower_95": float(np.quantile(samples, 0.025)),
        "upper_95": float(np.quantile(samples, 0.975)),
        "standard_error": float(samples.std(ddof=1)),
    }
