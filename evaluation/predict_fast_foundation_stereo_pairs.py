"""Run the official Fast-FoundationStereo ONNX model on a SCARED clip."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def preprocess(image: np.ndarray, height: int, width: int) -> np.ndarray:
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    image = (image.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(image.transpose(2, 0, 1)[None])


def main() -> None:
    args = parse_args()
    session = ort.InferenceSession(
        str(args.model),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    inputs = session.get_inputs()
    input_names = [item.name for item in inputs]
    height, width = inputs[0].shape[-2:]
    output_name = session.get_outputs()[0].name

    left_paths = sorted(
        (args.keyframe_dir / "data/left_rectified").glob("*.png")
    )[: args.max_frames]
    right_paths = sorted(
        (args.keyframe_dir / "data/right_rectified").glob("*.png")
    )[: args.max_frames]
    if len(left_paths) != args.max_frames or len(right_paths) != args.max_frames:
        raise RuntimeError(
            f"Need {args.max_frames} pairs, got {len(left_paths)}/{len(right_paths)}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, (left_path, right_path) in enumerate(
        zip(left_paths, right_paths)
    ):
        left = cv2.cvtColor(cv2.imread(str(left_path)), cv2.COLOR_BGR2RGB)
        right = cv2.cvtColor(cv2.imread(str(right_path)), cv2.COLOR_BGR2RGB)
        native_height, native_width = left.shape[:2]
        feed = {
            input_names[0]: preprocess(left, height, width),
            input_names[1]: preprocess(right, height, width),
        }
        disparity = session.run([output_name], feed)[0].squeeze()
        disparity = cv2.resize(
            disparity,
            (native_width, native_height),
            interpolation=cv2.INTER_LINEAR,
        )
        disparity *= native_width / width
        np.save(
            args.output_dir / f"disparity_{index:05d}.npy",
            disparity.astype(np.float32),
        )
    print(f"Wrote {len(left_paths)} predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
