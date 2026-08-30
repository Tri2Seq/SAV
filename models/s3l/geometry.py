"""Differentiable geometry used by temporal S3L supervision and alignment."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def axis_angle_to_matrix(vector: torch.Tensor) -> torch.Tensor:
    """Convert batched axis-angle vectors to rotation matrices."""
    angle = torch.linalg.vector_norm(vector, dim=-1, keepdim=True).clamp_min(1e-9)
    axis = vector / angle
    x, y, z = axis.unbind(-1)
    zeros = torch.zeros_like(x)
    skew = torch.stack(
        (zeros, -z, y, z, zeros, -x, -y, x, zeros), dim=-1
    ).reshape(*vector.shape[:-1], 3, 3)
    eye = torch.eye(3, device=vector.device, dtype=vector.dtype).expand_as(skew)
    sin = torch.sin(angle)[..., None]
    cos = torch.cos(angle)[..., None]
    return eye + sin * skew + (1.0 - cos) * (skew @ skew)


def transformation_from_parameters(
    axis_angle: torch.Tensor, translation: torch.Tensor
) -> torch.Tensor:
    rotation = axis_angle_to_matrix(axis_angle)
    transform = torch.eye(4, device=axis_angle.device, dtype=axis_angle.dtype)
    transform = transform.expand(axis_angle.shape[0], 4, 4).clone()
    transform[:, :3, :3] = rotation
    transform[:, :3, 3] = translation
    return transform


def scale_intrinsics(k: torch.Tensor, source_hw: tuple[int, int], target_hw: tuple[int, int]) -> torch.Tensor:
    source_h, source_w = source_hw
    target_h, target_w = target_hw
    scaled = k.clone()
    scaled[:, 0] *= target_w / source_w
    scaled[:, 1] *= target_h / source_h
    return scaled


def backproject(depth: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Backproject target-view depth to homogeneous camera points."""
    batch, _, height, width = depth.shape
    ys, xs = torch.meshgrid(
        torch.arange(height, device=depth.device, dtype=depth.dtype),
        torch.arange(width, device=depth.device, dtype=depth.dtype),
        indexing="ij",
    )
    pixels = torch.stack((xs, ys, torch.ones_like(xs)), dim=0).reshape(1, 3, -1)
    pixels = pixels.expand(batch, -1, -1)
    rays = torch.linalg.inv(k) @ pixels
    points = rays * depth.reshape(batch, 1, -1)
    return torch.cat((points, torch.ones(batch, 1, points.shape[-1], device=points.device, dtype=points.dtype)), dim=1)


def project(points: torch.Tensor, k: torch.Tensor, height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    xyz = points[:, :3]
    projected = k @ xyz
    z = projected[:, 2:3].clamp_min(1e-7)
    xy = projected[:, :2] / z
    x = 2.0 * xy[:, 0] / max(width - 1, 1) - 1.0
    y = 2.0 * xy[:, 1] / max(height - 1, 1) - 1.0
    grid = torch.stack((x, y), dim=-1).reshape(points.shape[0], height, width, 2)
    valid = (z.reshape(points.shape[0], 1, height, width) > 1e-6)
    valid &= (grid[..., 0].abs() <= 1.0).unsqueeze(1)
    valid &= (grid[..., 1].abs() <= 1.0).unsqueeze(1)
    return grid, valid


def warp_source_to_target(
    source: torch.Tensor,
    target_depth: torch.Tensor,
    k: torch.Tensor,
    source_from_target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a source-view tensor at pixels corresponding to target geometry."""
    # Camera inversion and projection are numerically unsafe in FP16 at native
    # resolution: slightly out-of-frame grids can produce NaNs in batched
    # grid_sample even when depth and pose are finite. Keep geometry in FP32
    # while the surrounding feature network remains under autocast.
    with torch.autocast(device_type=source.device.type, enabled=False):
        source_float = source.float()
        depth_float = target_depth.float()
        k_float = k.float()
        transform_float = source_from_target.float()
        height, width = depth_float.shape[-2:]
        points_target = backproject(depth_float, k_float)
        points_source = transform_float @ points_target
        grid, valid = project(points_source, k_float, height, width)
        warped = F.grid_sample(
            source_float, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
    return warped, valid.to(source.dtype)
