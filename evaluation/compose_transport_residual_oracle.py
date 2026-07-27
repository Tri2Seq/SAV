"""Add frozen-teacher transport residuals to a frozen self-distilled base."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher_dir", type=Path, required=True)
    parser.add_argument("--transported_teacher_dir", type=Path, required=True)
    parser.add_argument("--frozen_base_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    return parser.parse_args()


def numeric_key(path: Path) -> int:
    values = re.findall(r"\d+", path.stem)
    return int(values[-1]) if values else -1


def prediction_paths(path: Path) -> list[Path]:
    paths = sorted(path.glob("disparity_*.npy"), key=numeric_key)
    if not paths:
        raise RuntimeError(f"No predictions found in {path}")
    return paths


def main() -> None:
    args = parse_args()
    teacher_paths = prediction_paths(args.teacher_dir)
    transported_paths = prediction_paths(args.transported_teacher_dir)
    base_paths = prediction_paths(args.frozen_base_dir)
    if not len(teacher_paths) == len(transported_paths) == len(base_paths):
        raise RuntimeError(
            "Teacher, transported teacher, and base frame counts differ: "
            f"{len(teacher_paths)}, {len(transported_paths)}, {len(base_paths)}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    residual_magnitudes = []
    for index, paths in enumerate(
        zip(teacher_paths, transported_paths, base_paths)
    ):
        teacher = np.load(paths[0]).astype(np.float32).squeeze()
        transported = np.load(paths[1]).astype(np.float32).squeeze()
        frozen_base = np.load(paths[2]).astype(np.float32).squeeze()
        if teacher.shape != transported.shape or teacher.shape != frozen_base.shape:
            raise RuntimeError(
                f"Prediction shape mismatch at frame {index}: "
                f"{teacher.shape}, {transported.shape}, {frozen_base.shape}"
            )
        residual = transported - teacher
        oracle = frozen_base + residual
        if not np.isfinite(oracle).all():
            raise RuntimeError(f"Non-finite oracle prediction at frame {index}")
        np.save(
            args.output_dir / f"disparity_{index:05d}.npy",
            oracle.astype(np.float32),
        )
        residual_magnitudes.append(float(np.mean(np.abs(residual))))

    print(
        f"Wrote {len(base_paths)} oracle predictions to {args.output_dir}; "
        f"mean |transport residual|={np.mean(residual_magnitudes):.6f} px"
    )


if __name__ == "__main__":
    main()
