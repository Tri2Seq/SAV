"""SCARED video dataset for the S3L reproduction.

The split is defined at acquisition/keyframe level. D4 and D5 are rejected at
the API boundary because their calibration and temporal alignment violate the
geometric assumptions used by stereo and temporal reprojection losses.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


EXCLUDED_DATASETS = frozenset({4, 5})


@dataclass(frozen=True)
class S3LClip:
    dataset: int
    keyframe: int
    frame_count: int
    clip_root: Path
    calibration: Path


def _opencv_matrix(payload: dict, name: str) -> np.ndarray:
    entry = payload[name]
    return np.asarray(entry["data"], dtype=np.float64).reshape(entry["rows"], entry["cols"])


def load_rectified_calibration(path: Path) -> tuple[np.ndarray, float]:
    payload = json.loads(path.read_text())
    p1 = _opencv_matrix(payload, "P1")
    p2 = _opencv_matrix(payload, "P2")
    if not np.allclose(p1[:, :3], p2[:, :3], atol=1e-5):
        raise ValueError(f"Rectified projection matrices disagree in {path}")
    if abs(p2[0, 3]) < 1e-8 or abs(p2[1, 3]) > 1e-5:
        raise ValueError(f"Invalid rectified stereo translation in {path}")
    k = p1[:, :3].copy()
    baseline = abs(p2[0, 3] / p2[0, 0])
    return k, float(baseline)


def load_manifest(path: Path, split: str) -> list[S3LClip]:
    payload = json.loads(path.read_text())
    clips = []
    for item in payload[split]:
        dataset_id = int(item["dataset"])
        if dataset_id in EXCLUDED_DATASETS:
            raise ValueError(f"dataset_{dataset_id} is excluded from S3L reproduction")
        clips.append(
            S3LClip(
                dataset=dataset_id,
                keyframe=int(item["keyframe"]),
                frame_count=int(item["frame_count"]),
                clip_root=Path(item["clip_root"]),
                calibration=Path(item["calibration"]),
            )
        )
    return clips


class S3LScaredVideoDataset(Dataset):
    """Return fixed-length consecutive rectified stereo sequences."""

    def __init__(
        self,
        manifest: str | Path,
        split: str,
        sequence_length: int = 3,
        stride: int = 1,
        image_size: tuple[int, int] = (512, 640),
        include_ground_truth: bool = False,
    ) -> None:
        if split not in {"train", "test"}:
            raise ValueError(f"Unsupported split: {split}")
        if sequence_length < 1 or stride < 1:
            raise ValueError("sequence_length must be >=1 and stride must be positive")
        self.clips = load_manifest(Path(manifest), split)
        self.sequence_length = sequence_length
        self.stride = stride
        self.image_size = tuple(image_size)
        self.include_ground_truth = include_ground_truth
        self.samples: list[tuple[int, int]] = []
        span = (sequence_length - 1) * stride
        for clip_index, clip in enumerate(self.clips):
            self.samples.extend((clip_index, start) for start in range(clip.frame_count - span))

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _read_rgb(path: Path) -> torch.Tensor:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

    @staticmethod
    def _read_u16(path: Path, scale: float) -> torch.Tensor:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(path)
        return torch.from_numpy(image.astype(np.float32) / scale).unsqueeze(0)

    def _resize(self, value: torch.Tensor, mode: str) -> torch.Tensor:
        kwargs = {"align_corners": False} if mode in {"bilinear", "bicubic"} else {}
        return F.interpolate(value[None], self.image_size, mode=mode, **kwargs)[0]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        clip_index, start = self.samples[index]
        clip = self.clips[clip_index]
        data = clip.clip_root / "data"
        frame_ids = [start + offset * self.stride for offset in range(self.sequence_length)]
        left = torch.stack([self._read_rgb(data / "left_rectified" / f"{frame:06d}.png") for frame in frame_ids])
        right = torch.stack([self._read_rgb(data / "right_rectified" / f"{frame:06d}.png") for frame in frame_ids])
        native_h, native_w = left.shape[-2:]
        left = torch.stack([self._resize(image, "bilinear") for image in left])
        right = torch.stack([self._resize(image, "bilinear") for image in right])

        k_np, baseline = load_rectified_calibration(clip.calibration)
        k_np[0] *= self.image_size[1] / native_w
        k_np[1] *= self.image_size[0] / native_h
        result: dict[str, torch.Tensor | str | int] = {
            "left": left,
            "right": right,
            "intrinsics": torch.from_numpy(k_np).float(),
            "baseline": torch.tensor(baseline, dtype=torch.float32),
            "focal_baseline": torch.tensor(k_np[0, 0] * baseline, dtype=torch.float32),
            "dataset": clip.dataset,
            "keyframe": clip.keyframe,
            "frame_ids": torch.tensor(frame_ids, dtype=torch.long),
            "clip_id": f"d{clip.dataset}k{clip.keyframe}",
        }
        if self.include_ground_truth:
            disparity = torch.stack(
                [self._read_u16(data / "disparity" / f"{frame:06d}.png", 128.0) for frame in frame_ids]
            )
            disparity = torch.stack([self._resize(item, "nearest") for item in disparity])
            disparity *= self.image_size[1] / native_w
            depth = torch.stack(
                [self._read_u16(data / "depthmap_rectified" / f"{frame:06d}.png", 1.0) for frame in frame_ids]
            )
            depth = torch.stack([self._resize(item, "nearest") for item in depth])
            result["disparity_gt"] = disparity
            result["depth_gt"] = depth
        return result


def assert_no_excluded_datasets(clips: Iterable[S3LClip]) -> None:
    found = sorted({clip.dataset for clip in clips} & EXCLUDED_DATASETS)
    if found:
        raise AssertionError(f"Excluded SCARED datasets entered the protocol: {found}")
