"""Fused CUDA z-buffer used by kinematic metric memory."""

import torch
import triton
import triton.language as tl


@triton.jit
def _zbuffer_kernel(
    points,
    zbuffer,
    focal_x,
    focal_y,
    cx,
    cy,
    height: tl.constexpr,
    width: tl.constexpr,
    count: tl.constexpr,
    block_size: tl.constexpr,
):
    offset = tl.program_id(0) * block_size + tl.arange(0, block_size)
    mask = offset < count
    x = tl.load(points + 3 * offset, mask=mask)
    y = tl.load(points + 3 * offset + 1, mask=mask)
    z = tl.load(points + 3 * offset + 2, mask=mask)
    u0 = tl.floor(focal_x * x / z + cx).to(tl.int32)
    v0 = tl.floor(focal_y * y / z + cy).to(tl.int32)
    valid = mask & (z > 0)
    for neighbor in tl.static_range(4):
        u = u0 + neighbor % 2
        v = v0 + neighbor // 2
        inside = valid & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        tl.atomic_min(zbuffer + v * width + u, z, mask=inside)


def render_zbuffer(
    points: torch.Tensor,
    height: int,
    width: int,
    focal: float,
    cx: float,
    cy: float,
    focal_y: float | None = None,
) -> torch.Tensor:
    focal_y = focal if focal_y is None else focal_y
    zbuffer = torch.full(
        (height * width,),
        float("inf"),
        dtype=torch.float32,
        device=points.device,
    )
    block_size = 256
    _zbuffer_kernel[(triton.cdiv(len(points), block_size),)](
        points,
        zbuffer,
        focal,
        focal_y,
        cx,
        cy,
        height,
        width,
        len(points),
        block_size,
    )
    return zbuffer.view(height, width)


@triton.jit
def _offset_zbuffer_kernel(
    points,
    offsets,
    zbuffer,
    focal_x,
    focal_y,
    cx,
    cy,
    height: tl.constexpr,
    width: tl.constexpr,
    count: tl.constexpr,
    block_size: tl.constexpr,
):
    offset = tl.program_id(0) * block_size + tl.arange(0, block_size)
    mask = offset < count
    x = tl.load(points + 3 * offset, mask=mask)
    y = tl.load(points + 3 * offset + 1, mask=mask)
    z = tl.load(points + 3 * offset + 2, mask=mask)
    du = tl.load(offsets + 2 * offset, mask=mask)
    dv = tl.load(offsets + 2 * offset + 1, mask=mask)
    u0 = tl.floor(focal_x * x / z + cx + du).to(tl.int32)
    v0 = tl.floor(focal_y * y / z + cy + dv).to(tl.int32)
    valid = mask & (z > 0)
    for neighbor in tl.static_range(4):
        u = u0 + neighbor % 2
        v = v0 + neighbor // 2
        inside = valid & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        tl.atomic_min(zbuffer + v * width + u, z, mask=inside)


def render_zbuffer_with_offsets(
    points: torch.Tensor,
    offsets: torch.Tensor,
    height: int,
    width: int,
    focal: float,
    cx: float,
    cy: float,
    focal_y: float | None = None,
) -> torch.Tensor:
    focal_y = focal if focal_y is None else focal_y
    zbuffer = torch.full(
        (height * width,),
        float("inf"),
        dtype=torch.float32,
        device=points.device,
    )
    block_size = 256
    _offset_zbuffer_kernel[(triton.cdiv(len(points), block_size),)](
        points,
        offsets,
        zbuffer,
        focal,
        focal_y,
        cx,
        cy,
        height,
        width,
        len(points),
        block_size,
    )
    return zbuffer.view(height, width)
