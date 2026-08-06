"""Phase-A screen for sequence-consistent residual epipolar rotation."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from stereoanyvideo.evaluation.probe_apct_candidate_recall import (
    extract_features,
    load_checkpoint,
)
from stereoanyvideo.evaluation.residual_epipolar_geometry import (
    field_comparison,
    fit_vertical_rotation,
    rotation_field,
    rotation_homography,
    scaled_intrinsic,
    transform_points,
)
from stereoanyvideo.models.core.stereoanyvideo import StereoAnyVideo


SCARED_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared_processed"
)
BLOCKS = ((0, 10), (20, 30), (40, 50), (60, 70))
DX = np.arange(-4.0, 4.0001, 0.25)
DY = np.arange(-3.0, 3.0001, 0.25)
HORIZONTAL_OFFSETS = np.array((-4, -2, -1, 0, 1, 2, 4), np.float32)
DISPARITY_SCALE = 128.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("synthetic", "real"), required=True)
    parser.add_argument("--clip", choices=("d1_k1", "d2_k1", "d5_k2"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/StereoAnyVideo_MIX.pth"),
    )
    parser.add_argument("--input_height", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def clip_root(name: str) -> Path:
    match = re.fullmatch(r"d(\d+)_k(\d+)", name)
    if match is None:
        raise ValueError(name)
    dataset, keyframe = match.groups()
    return SCARED_ROOT / f"dataset_{dataset}" / f"keyframe_{keyframe}"


def load_model(checkpoint: Path) -> StereoAnyVideo:
    model = StereoAnyVideo(mixed_precision=False)
    load_checkpoint(model, checkpoint)
    return model.cuda().eval()


def load_intrinsic(root: Path) -> np.ndarray:
    calibration = json.loads((root / "stereo_calib.json").read_text())
    p2 = np.asarray(calibration["P2"]["data"], np.float64).reshape(3, 4)
    return p2[:, :3]


def load_block(
    root: Path,
    start: int,
    end: int,
    input_height: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, int]]:
    data = root / "data"
    left_paths = sorted((data / "left_rectified").glob("*.png"))[start:end]
    right_paths = sorted((data / "right_rectified").glob("*.png"))[start:end]
    disparity_paths = sorted((data / "disparity").glob("*.png"))[start:end]
    if not (len(left_paths) == len(right_paths) == len(disparity_paths) == 10):
        raise RuntimeError(f"Incomplete block {root.name} [{start},{end})")

    pairs = []
    disparities = []
    native_size = None
    for left_path, right_path, disparity_path in zip(
        left_paths, right_paths, disparity_paths
    ):
        images = []
        for path in (left_path, right_path):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise IOError(path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            native_size = (image.shape[1], image.shape[0])
            images.append(
                torch.from_numpy(np.ascontiguousarray(image))
                .permute(2, 0, 1)
                .float()
            )
        pairs.append(torch.stack(images))
        raw = cv2.imread(str(disparity_path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise IOError(disparity_path)
        disparities.append(
            torch.from_numpy(raw.astype(np.float32) / DISPARITY_SCALE)
        )

    images = torch.stack(pairs)
    disparity = torch.stack(disparities)[:, None]
    native_height, native_width = disparity.shape[-2:]
    input_width = round(native_width * input_height / native_height)
    images = F.interpolate(
        images.flatten(0, 1),
        (input_height, input_width),
        mode="bilinear",
        align_corners=False,
    ).unflatten(0, (10, 2))
    valid = disparity > 0
    support = F.interpolate(
        valid.float(),
        (input_height, input_width),
        mode="bilinear",
        align_corners=False,
    )
    disparity = F.interpolate(
        disparity * valid,
        (input_height, input_width),
        mode="bilinear",
        align_corners=False,
    ) / support.clamp_min(1e-6)
    disparity *= input_width / native_width
    return images, disparity[:, 0], support[:, 0] > 0.999, native_size


def zncc_descriptor(images: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    images = images.cuda() / 255.0
    gray = (
        0.299 * images[:, 0:1]
        + 0.587 * images[:, 1:2]
        + 0.114 * images[:, 2:3]
    )
    sobel_x = gray.new_tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    ).view(1, 1, 3, 3)
    sobel_y = sobel_x.transpose(-1, -2)
    gradient = torch.sqrt(
        F.conv2d(gray, sobel_x, padding=1).square()
        + F.conv2d(gray, sobel_y, padding=1).square()
        + 1e-8
    )
    gradient = F.interpolate(
        gradient, size=size, mode="bilinear", align_corners=False
    )
    patches = F.unfold(gradient, kernel_size=9, padding=4).view(
        images.shape[0], 81, *size
    )
    patches = patches - patches.mean(dim=1, keepdim=True)
    return F.normalize(patches, dim=1)


@torch.inference_mode()
def descriptors(
    model: StereoAnyVideo,
    images: torch.Tensor,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    sav_left, sav_right = extract_features(model, images[:, 0], images[:, 1])
    size = sav_left.shape[-2:]
    return {
        "sav": (F.normalize(sav_left, dim=1), F.normalize(sav_right, dim=1)),
        "zncc": (
            zncc_descriptor(images[:, 0], size),
            zncc_descriptor(images[:, 1], size),
        ),
    }


def feature_targets(
    disparity: torch.Tensor,
    valid: torch.Tensor,
    feature_size: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    height, width = feature_size
    input_width = disparity.shape[-1]
    support = F.interpolate(
        valid[:, None].float().cuda(),
        feature_size,
        mode="bilinear",
        align_corners=False,
    )
    target = F.interpolate(
        (disparity * valid)[:, None].cuda(),
        feature_size,
        mode="bilinear",
        align_corners=False,
    ) / support.clamp_min(1e-6)
    target[:, 0] *= width / input_width
    return target[:, 0], support[:, 0] > 0.999


@torch.inference_mode()
def profile_evidence(
    left: torch.Tensor,
    right: torch.Tensor,
    disparity: torch.Tensor,
    valid: torch.Tensor,
    anchor_jitter: float = 0.0,
) -> dict[str, np.ndarray]:
    frames, _, height, width = left.shape
    input_height, input_width = disparity.shape[-2:]
    target, feature_valid = feature_targets(
        disparity + anchor_jitter, valid, (height, width)
    )
    scale_x = width / input_width
    scale_y = height / input_height
    dx_values = left.new_tensor(DX) * scale_x
    dy_values = left.new_tensor(DY) * scale_y
    yy, xx = torch.meshgrid(
        torch.arange(height, device=left.device),
        torch.arange(width, device=left.device),
        indexing="ij",
    )
    base_x = xx[None].float() - target
    best = torch.full_like(base_x, -torch.inf)
    second = torch.full_like(base_x, -torch.inf)
    best_dx = torch.zeros_like(base_x)
    best_dy = torch.zeros_like(base_x)

    for dy_index, dy in enumerate(dy_values):
        dy_best = torch.full_like(base_x, -torch.inf)
        dy_dx = torch.zeros_like(base_x)
        for start in range(0, len(DX), 11):
            offsets = dx_values[start : start + 11]
            sample_x = base_x[:, None] + offsets[None, :, None, None]
            sample_y = (
                yy[None, None].float() + dy
            ).expand(frames, len(offsets), -1, -1)
            grid = torch.stack(
                (
                    2 * sample_x / max(width - 1, 1) - 1,
                    2 * sample_y / max(height - 1, 1) - 1,
                ),
                dim=-1,
            )
            sampled = F.grid_sample(
                right[:, None]
                .expand(-1, len(offsets), -1, -1, -1)
                .flatten(0, 1),
                grid.flatten(0, 1),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            ).unflatten(0, (frames, len(offsets)))
            scores = (left[:, None] * sampled).sum(dim=2)
            chunk_best, chunk_index = scores.max(dim=1)
            update = chunk_best > dy_best
            dy_best = torch.where(update, chunk_best, dy_best)
            dy_dx = torch.where(
                update,
                offsets[chunk_index],
                dy_dx,
            )
        better = dy_best > best
        second = torch.where(better, best, torch.maximum(second, dy_best))
        best = torch.where(better, dy_best, best)
        best_dx = torch.where(better, dy_dx, best_dx)
        best_dy = torch.where(better, dy, best_dy)

    boundary = 4
    profile_mask = (
        feature_valid
        & (xx[None] >= boundary)
        & (xx[None] < width - boundary)
        & (yy[None] >= boundary)
        & (yy[None] < height - boundary)
        & (base_x >= -DX.min() * scale_x)
        & (base_x <= width - 1 - DX.max() * scale_x)
    )
    grad_x = F.pad(
        (target[:, :, 1:] - target[:, :, :-1]).abs(),
        (0, 1, 0, 0),
    )
    grad_y = F.pad(
        (target[:, 1:, :] - target[:, :-1, :]).abs(),
        (0, 0, 0, 1),
    )
    gradient = torch.maximum(grad_x, grad_y)
    gradient_limit = torch.quantile(gradient[profile_mask], 0.9)
    margin = best - second
    margin_limit = torch.quantile(margin[profile_mask], 0.2)
    profile_mask &= gradient <= gradient_limit
    profile_mask &= margin >= margin_limit

    x_canvas = (xx.float() + 0.5) / scale_x - 0.5
    y_canvas = (yy.float() + 0.5) / scale_y - 0.5
    target_canvas = target / scale_x
    left_points = torch.stack(
        (
            x_canvas[None].expand(frames, -1, -1),
            y_canvas[None].expand(frames, -1, -1),
        ),
        dim=-1,
    )
    right_points = torch.stack(
        (
            left_points[..., 0] - target_canvas + best_dx / scale_x,
            left_points[..., 1] + best_dy / scale_y,
        ),
        dim=-1,
    )
    return {
        "left_points": left_points[profile_mask].cpu().numpy(),
        "right_points": right_points[profile_mask].cpu().numpy(),
        "margin": margin[profile_mask].cpu().numpy(),
        "mask": profile_mask.cpu().numpy(),
        "peak_dx_pixels": (best_dx / scale_x).cpu().numpy(),
        "peak_dy_pixels": (best_dy / scale_y).cpu().numpy(),
        "gradient_limit": np.array(float(gradient_limit)),
        "margin_limit": np.array(float(margin_limit)),
    }


def fit_evidence(
    evidence: dict[str, np.ndarray],
    intrinsic: np.ndarray,
    shuffle: bool = False,
) -> dict:
    left = evidence["left_points"]
    right = evidence["right_points"].copy()
    if len(left) > 20000:
        indices = np.linspace(0, len(left) - 1, 20000).round().astype(int)
        left = left[indices]
        right = right[indices]
    if shuffle:
        right = right[np.random.default_rng(0).permutation(len(right))]
    return fit_vertical_rotation(left, right, intrinsic, huber_scale=0.5)


def torch_homography(
    rotation: np.ndarray,
    intrinsic: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    return torch.as_tensor(
        rotation_homography(rotation, intrinsic),
        dtype=torch.float32,
        device=device,
    )


@torch.inference_mode()
def candidate_metrics(
    left: torch.Tensor,
    right: torch.Tensor,
    disparity: torch.Tensor,
    valid: torch.Tensor,
    evidence: dict[str, np.ndarray],
    rotation: np.ndarray,
    canvas_intrinsic: np.ndarray,
) -> dict[str, float]:
    frames, _, height, width = left.shape
    input_height, input_width = disparity.shape[-2:]
    target, feature_valid = feature_targets(disparity, valid, (height, width))
    scale_x = width / input_width
    scale_y = height / input_height
    feature_intrinsic = scaled_intrinsic(
        canvas_intrinsic,
        (input_width, input_height),
        (width, height),
    )
    pullback = torch.linalg.inv(
        torch_homography(rotation, feature_intrinsic, left.device)
    )
    yy, xx = torch.meshgrid(
        torch.arange(height, device=left.device),
        torch.arange(width, device=left.device),
        indexing="ij",
    )
    offsets = left.new_tensor(HORIZONTAL_OFFSETS) * scale_x
    nominal_x = (
        xx[None, None].float()
        - target[:, None]
        - offsets[None, :, None, None]
    )
    nominal_y = yy[None, None].float().expand_as(nominal_x)
    ones = torch.ones_like(nominal_x)
    nominal = torch.stack((nominal_x, nominal_y, ones), dim=-1)
    observed = nominal @ pullback.T
    observed_xy = observed[..., :2] / observed[..., 2:3]
    grid = torch.stack(
        (
            2 * observed_xy[..., 0] / max(width - 1, 1) - 1,
            2 * observed_xy[..., 1] / max(height - 1, 1) - 1,
        ),
        dim=-1,
    )
    sampled = F.grid_sample(
        right[:, None]
        .expand(-1, len(HORIZONTAL_OFFSETS), -1, -1, -1)
        .flatten(0, 1),
        grid.flatten(0, 1),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).unflatten(0, (frames, len(HORIZONTAL_OFFSETS)))
    scores = (left[:, None] * sampled).sum(dim=2)
    fixed_mask = torch.from_numpy(evidence["mask"]).to(left.device)
    mask = feature_valid & fixed_mask
    mask &= (observed_xy[..., 0] >= 0).all(dim=1)
    mask &= (observed_xy[..., 0] <= width - 1).all(dim=1)
    mask &= (observed_xy[..., 1] >= 0).all(dim=1)
    mask &= (observed_xy[..., 1] <= height - 1).all(dim=1)
    zero = int(np.where(HORIZONTAL_OFFSETS == 0)[0][0])
    positive = scores[:, zero]
    negative = torch.cat((scores[:, :zero], scores[:, zero + 1 :]), dim=1)
    return {
        "pixels": int(mask.sum()),
        "top1_pct": float(
            (scores.argmax(dim=1)[mask] == zero).float().mean() * 100
        ),
        "pairwise_pct": float(
            (positive[:, None] > negative)
            .float()
            .permute(0, 2, 3, 1)[mask]
            .mean()
            * 100
        ),
        "mean_margin": float(
            (positive - negative.max(dim=1).values)[mask].mean()
        ),
    }


def json_fit(fit: dict) -> dict:
    return {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in fit.items()
    }


def aggregate_fits(fits: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    rotation = np.median(
        np.stack([fit["rotation"] for fit in fits]), axis=0
    )
    covariance = np.median(
        np.stack([fit["covariance"] for fit in fits]), axis=0
    )
    return rotation, covariance


def run_real(args: argparse.Namespace) -> dict:
    if args.clip is None:
        raise ValueError("--clip is required in real mode")
    root = clip_root(args.clip)
    model = load_model(args.checkpoint)
    block_data = []
    native_size = None
    for start, end in BLOCKS:
        images, disparity, valid, native_size = load_block(
            root, start, end, args.input_height
        )
        block_descriptors = descriptors(model, images)
        evidence = {
            name: profile_evidence(
                left, right, disparity, valid
            )
            for name, (left, right) in block_descriptors.items()
        }
        block_data.append(
            {
                "images": images,
                "disparity": disparity,
                "valid": valid,
                "descriptors": block_descriptors,
                "evidence": evidence,
            }
        )
    input_size = (
        block_data[0]["images"].shape[-1],
        block_data[0]["images"].shape[-2],
    )
    intrinsic = scaled_intrinsic(
        load_intrinsic(root), native_size, input_size
    )

    fits = {"sav": [], "zncc": []}
    shuffled = {"sav": [], "zncc": []}
    for data in block_data:
        for name in fits:
            fits[name].append(
                fit_evidence(data["evidence"][name], intrinsic)
            )
            shuffled[name].append(
                fit_evidence(
                    data["evidence"][name], intrinsic, shuffle=True
                )
            )

    targets = []
    for target_index, data in enumerate(block_data):
        source_indices = [
            index for index in range(len(BLOCKS)) if index != target_index
        ]
        target = {
            "block": list(BLOCKS[target_index]),
            "directions": {},
        }
        for fit_name, score_name in (("sav", "zncc"), ("zncc", "sav")):
            rotation, covariance = aggregate_fits(
                [fits[fit_name][index] for index in source_indices]
            )
            shuffled_rotation, _ = aggregate_fits(
                [shuffled[fit_name][index] for index in source_indices]
            )
            left, right = data["descriptors"][score_name]
            common = {
                "left": left,
                "right": right,
                "disparity": data["disparity"],
                "valid": data["valid"],
                "evidence": data["evidence"][score_name],
                "canvas_intrinsic": intrinsic,
            }
            metrics = {
                "zero": candidate_metrics(rotation=np.zeros(3), **common),
                "fitted": candidate_metrics(rotation=rotation, **common),
                "sign_inverted": candidate_metrics(
                    rotation=-rotation, **common
                ),
                "association_shuffled": candidate_metrics(
                    rotation=shuffled_rotation, **common
                ),
            }
            target["directions"][f"{fit_name}_to_{score_name}"] = {
                "rotation": rotation.tolist(),
                "covariance": covariance.tolist(),
                "metrics": metrics,
                "top1_gain_points": (
                    metrics["fitted"]["top1_pct"]
                    - metrics["zero"]["top1_pct"]
                ),
                "pairwise_gain_points": (
                    metrics["fitted"]["pairwise_pct"]
                    - metrics["zero"]["pairwise_pct"]
                ),
            }
        sav_rotation, sav_covariance = aggregate_fits(
            [fits["sav"][index] for index in source_indices]
        )
        zncc_rotation, zncc_covariance = aggregate_fits(
            [fits["zncc"][index] for index in source_indices]
        )
        target["descriptor_field_agreement"] = field_comparison(
            sav_rotation,
            zncc_rotation,
            intrinsic,
            *input_size,
            sav_covariance,
            zncc_covariance,
        )
        targets.append(target)

    return {
        "mode": "real",
        "clip": args.clip,
        "data_scope": "adaptation training only",
        "input_size": list(input_size),
        "native_size": list(native_size),
        "canvas_intrinsic": intrinsic.tolist(),
        "blocks": [
            {
                "block": list(BLOCKS[index]),
                "fits": {
                    name: json_fit(fits[name][index]) for name in fits
                },
                "association_shuffled_fits": {
                    name: json_fit(shuffled[name][index]) for name in shuffled
                },
            }
            for index in range(len(BLOCKS))
        ],
        "targets": targets,
    }


def shift_right(images: torch.Tensor, disparity: int) -> torch.Tensor:
    right = torch.zeros_like(images)
    right[..., :-disparity] = images[..., disparity:]
    return right


def image_domain_observation(
    nominal: torch.Tensor,
    homography: np.ndarray,
) -> torch.Tensor:
    frames, _, height, width = nominal.shape
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )
    observed_points = np.stack((xx.ravel(), yy.ravel()), axis=1)
    source = transform_points(observed_points, homography).reshape(
        height, width, 2
    )
    outputs = []
    for frame in nominal:
        image = frame.permute(1, 2, 0).cpu().numpy()
        warped = cv2.remap(
            image,
            source[..., 0].astype(np.float32),
            source[..., 1].astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        outputs.append(
            torch.from_numpy(warped).permute(2, 0, 1).float()
        )
    return torch.stack(outputs)


def synthetic_rotation(
    magnitude: float,
    sign: int,
    intrinsic: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    if magnitude == 0:
        return np.zeros(3, dtype=np.float64)
    rotation = np.array([sign * magnitude / intrinsic[1, 1], 0.0, 0.0])
    xs = np.linspace(16, width - 17, 32)
    ys = np.linspace(16, height - 17, 24)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    points = np.stack((xx.ravel(), yy.ravel()), axis=1)
    field = rotation_field(rotation, intrinsic, points)
    actual = np.median(np.abs(field[:, 1]))
    return rotation * (magnitude / max(actual, 1e-9))


def run_synthetic(args: argparse.Namespace) -> dict:
    root = clip_root("d1_k1")
    images, _, _, native_size = load_block(root, 0, 10, args.input_height)
    left = images[[0, 5], 0]
    height, width = left.shape[-2:]
    input_size = (width, height)
    intrinsic = scaled_intrinsic(
        load_intrinsic(root), native_size, input_size
    )
    model = load_model(args.checkpoint)
    nominal_right = shift_right(left, 16)
    disparity = torch.full((2, height, width), 16.0)
    valid = torch.zeros_like(disparity, dtype=torch.bool)
    valid[:, 8:-8, 24:-8] = True
    cases = []
    for magnitude in (0.0, 0.25, 0.5, 1.0):
        signs = (1,) if magnitude == 0 else (-1, 1)
        for sign in signs:
            expected = synthetic_rotation(
                magnitude, sign, intrinsic, width, height
            )
            homography = rotation_homography(expected, intrinsic)
            observed_right = image_domain_observation(
                nominal_right, homography
            )
            pair = torch.stack((left, observed_right), dim=1)
            case_descriptors = descriptors(model, pair)
            case = {
                "magnitude_pixels": magnitude,
                "sign": sign,
                "expected_rotation": expected.tolist(),
                "descriptors": {},
            }
            for name, (feature_left, feature_right) in case_descriptors.items():
                evidence = profile_evidence(
                    feature_left,
                    feature_right,
                    disparity,
                    valid,
                )
                fit = fit_evidence(evidence, intrinsic)
                comparison = field_comparison(
                    expected,
                    fit["rotation"],
                    intrinsic,
                    width,
                    height,
                )
                case["descriptors"][name] = {
                    "fit": json_fit(fit),
                    "comparison": comparison,
                }
            cases.append(case)

    zero_pair = torch.stack((left, nominal_right), dim=1)
    zero_descriptors = descriptors(model, zero_pair)
    jitter = {}
    for amount in (-1.0, -0.5, 0.0, 0.5, 1.0):
        jitter[str(amount)] = {}
        for name, (feature_left, feature_right) in zero_descriptors.items():
            evidence = profile_evidence(
                feature_left,
                feature_right,
                disparity,
                valid,
                anchor_jitter=amount,
            )
            fit = fit_evidence(evidence, intrinsic)
            field = field_comparison(
                np.zeros(3),
                fit["rotation"],
                intrinsic,
                width,
                height,
            )
            jitter[str(amount)][name] = {
                "fit": json_fit(fit),
                "zero_field_error": field,
            }

    expected = synthetic_rotation(1.0, 1, intrinsic, width, height)
    grid_y, grid_x = np.meshgrid(
        np.linspace(16, height - 17, 32),
        np.linspace(16, width - 17, 40),
        indexing="ij",
    )
    nominal = np.stack((grid_x.ravel(), grid_y.ravel()), axis=1)
    observed = transform_points(
        nominal,
        np.linalg.inv(rotation_homography(expected, intrinsic)),
    )
    swap_fit = fit_vertical_rotation(observed, nominal, intrinsic)
    swap = {
        "expected_inverse_rotation": (-expected).tolist(),
        "fit": json_fit(swap_fit),
        "comparison": field_comparison(
            -expected,
            swap_fit["rotation"],
            intrinsic,
            width,
            height,
        ),
    }
    return {
        "mode": "synthetic",
        "data_scope": "training images with known synthetic geometry",
        "input_size": list(input_size),
        "canvas_intrinsic": intrinsic.tolist(),
        "cases": cases,
        "horizontal_anchor_jitter": jitter,
        "analytic_swap": swap,
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    result = run_synthetic(args) if args.mode == "synthetic" else run_real(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "mode": args.mode}))


if __name__ == "__main__":
    main()
