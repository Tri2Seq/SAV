"""Refine a PromptStereo anchor with frozen MVSAnywhere matching features."""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import antialiased_cnns


OFFSETS = torch.arange(-16, 17, dtype=torch.float32)
IMAGE_HEIGHT = 480
IMAGE_WIDTH = 640


class ResnetMatchingEncoder(nn.Module):
    """Exact matching branch used by the official MVSAnywhere checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        encoder = antialiased_cnns.resnet18(pretrained=False)
        self.net = nn.Sequential(
            encoder.conv1,
            encoder.bn1,
            encoder.relu,
            encoder.maxpool,
            encoder.layer1,
            nn.Conv2d(64, 128, 1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(
                128,
                16,
                3,
                padding=1,
                padding_mode="replicate",
            ),
            nn.InstanceNorm2d(16),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.net(image)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--raw_keyframe_dir", type=Path, required=True)
    parser.add_argument("--prediction_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    return parser.parse_args()


def matrix(calibration: dict, name: str) -> np.ndarray:
    item = calibration[name]
    return np.asarray(item["data"], dtype=np.float32).reshape(
        item["rows"], item["cols"]
    )


def load_poses(path: Path, count: int) -> list[np.ndarray]:
    poses = []
    with tarfile.open(path, "r:gz") as archive:
        for index in range(count):
            member = archive.extractfile(f"frame_data{index:06d}.json")
            if member is None:
                raise RuntimeError(f"Missing pose {index}")
            poses.append(
                np.asarray(
                    json.loads(member.read())["camera-pose"],
                    dtype=np.float32,
                )
            )
    return poses


def load_encoder(checkpoint: Path) -> ResnetMatchingEncoder:
    model = ResnetMatchingEncoder()
    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    state = state.get("state_dict", state)
    matching_state = (
        {
            key.removeprefix("matching_model."): value
            for key, value in state.items()
            if key.startswith("matching_model.")
        }
        if any(key.startswith("matching_model.") for key in state)
        else state
    )
    model.load_state_dict(matching_state, strict=True)
    return model.cuda().eval()


def load_images(keyframe_dir: Path) -> torch.Tensor:
    frames = []
    for index in range(4):
        for camera in ("left_rectified", "right_rectified"):
            path = keyframe_dir / "data" / camera / f"{index:06d}.png"
            image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            image = cv2.resize(
                image,
                (IMAGE_WIDTH, IMAGE_HEIGHT),
                interpolation=cv2.INTER_AREA,
            )
            frames.append(
                torch.from_numpy(np.ascontiguousarray(image))
                .permute(2, 0, 1)
                .float()
                / 255.0
            )
    images = torch.stack(frames).cuda()
    mean = images.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = images.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (images - mean) / std


def source_transforms(
    calibration: dict,
    poses: list[np.ndarray],
) -> list[np.ndarray]:
    rectification = np.eye(4, dtype=np.float32)
    rectification[:3, :3] = matrix(calibration, "R1")
    reference_to_keyframe = np.linalg.inv(poses[0]) @ np.linalg.inv(
        rectification
    )
    projection_right = matrix(calibration, "P2")
    right_from_left = np.eye(4, dtype=np.float32)
    right_from_left[0, 3] = (
        projection_right[0, 3] / projection_right[0, 0]
    )

    transforms = [right_from_left]
    for index in range(1, 4):
        left_from_reference = (
            rectification @ poses[index] @ reference_to_keyframe
        )
        transforms.extend(
            (left_from_reference, right_from_left @ left_from_reference)
        )
    return transforms


@torch.inference_mode()
def bundle_energy(
    reference: torch.Tensor,
    sources: torch.Tensor,
    base_disparity: torch.Tensor,
    intrinsics: torch.Tensor,
    transforms: torch.Tensor,
    depth_to_disparity: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, _, height, width = reference.shape
    yy, xx = torch.meshgrid(
        torch.arange(height, device=reference.device),
        torch.arange(width, device=reference.device),
        indexing="ij",
    )
    disparity = base_disparity[:, None] + OFFSETS.to(reference.device)[
        None, :, None, None
    ]
    depth = depth_to_disparity / disparity.clamp_min(1e-3)

    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    points = torch.stack(
        (
            (xx[None, None] - cx) * depth / fx,
            (yy[None, None] - cy) * depth / fy,
            depth,
        ),
        dim=-1,
    )
    reference = F.normalize(reference, dim=1)
    sources = F.normalize(sources, dim=1)
    per_view_energy = []
    per_view_valid = []
    for source, transform in zip(sources, transforms):
        source_points = (
            points @ transform[:3, :3].T + transform[:3, 3]
        )
        z = source_points[..., 2]
        u = fx * source_points[..., 0] / z + cx
        v = fy * source_points[..., 1] / z + cy
        valid = (
            (z > 0)
            & (u > 2)
            & (u < width - 3)
            & (v > 2)
            & (v < height - 3)
        )
        grid = torch.stack(
            (
                2.0 * (u + 0.5) / width - 1.0,
                2.0 * (v + 0.5) / height - 1.0,
            ),
            dim=-1,
        )
        sampled = F.grid_sample(
            source[None].expand(len(OFFSETS), -1, -1, -1),
            grid[0],
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        energy = 1.0 - (reference[:, None] * sampled[None]).sum(dim=2)
        per_view_energy.append(energy[0])
        per_view_valid.append(valid[0])

    energies = torch.stack(per_view_energy)
    valid = torch.stack(per_view_valid)
    energies[~valid] = torch.nan
    median_energy = torch.nanmedian(energies, dim=0).values
    supported = valid.sum(dim=0) >= 3
    median_energy[~supported] = torch.inf
    return median_energy, supported


def main() -> None:
    args = parse_args()
    print("loading geometry", flush=True)
    calibration = json.loads(
        (args.keyframe_dir / "stereo_calib.json").read_text()
    )
    projection = matrix(calibration, "P1")
    depth_to_disparity = -float(matrix(calibration, "P2")[0, 3])
    poses = load_poses(
        args.raw_keyframe_dir / "data/frame_data.tar.gz",
        4,
    )
    transforms = torch.from_numpy(
        np.stack(source_transforms(calibration, poses))
    ).cuda()

    print("loading frozen encoder", flush=True)
    encoder = load_encoder(args.checkpoint)
    print("extracting features", flush=True)
    with torch.inference_mode():
        features = encoder(load_images(args.keyframe_dir))
    reference = features[0:1]
    sources = features[1:]
    feature_height, feature_width = reference.shape[-2:]

    base_native = np.load(
        args.prediction_dir / "disparity_00000.npy"
    ).astype(np.float32).squeeze()
    base_small = torch.from_numpy(
        cv2.resize(
            base_native,
            (feature_width, feature_height),
            interpolation=cv2.INTER_LINEAR,
        )
    )[None].cuda()
    intrinsics = torch.from_numpy(projection[:, :3]).cuda()
    intrinsics[0] *= feature_width / base_native.shape[1]
    intrinsics[1] *= feature_height / base_native.shape[0]

    print("evaluating bundle candidates", flush=True)
    energy, support = bundle_energy(
        reference,
        sources,
        base_small,
        intrinsics,
        transforms,
        depth_to_disparity,
    )
    best = energy.argmin(dim=0)
    offset = OFFSETS.cuda()[best]
    no_candidate = ~torch.isfinite(energy).any(dim=0)
    offset[no_candidate] = 0
    native_offset = F.interpolate(
        offset[None, None],
        size=base_native.shape,
        mode="nearest",
    )[0, 0].cpu().numpy()
    output = np.maximum(base_native + native_offset, 1e-3)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "disparity_00000.npy", output)
    diagnostics = {
        "feature_shape": list(features.shape),
        "supported_candidate_fraction": float(support.any(dim=0).float().mean()),
        "changed_fraction": float((native_offset != 0).mean()),
        "mean_absolute_offset_px": float(np.abs(native_offset).mean()),
    }
    (args.output_dir / "bundle_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2) + "\n"
    )
    print(json.dumps(diagnostics))


if __name__ == "__main__":
    main()
