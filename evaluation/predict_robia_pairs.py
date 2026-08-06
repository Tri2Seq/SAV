"""Run the official RobIA AttEx-MoE stereo model on rectified pairs."""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


ROBIA_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/RobIA"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(ROBIA_ROOT / "vendor"))
    sys.path.insert(0, str(ROBIA_ROOT))
    sys.modules.setdefault("wandb", types.ModuleType("wandb"))
    from ruamel.yaml import YAML

    from models.builder import build_model

    config = YAML().load((ROBIA_ROOT / "cfgs/coex.yaml").read_text())
    config["MoE"] = {
        "num_experts": 4,
        "top_k": 2,
    }
    config["backbone"]["type"] = "mobilenetv2_100_attex_moe"
    model = build_model("robia")(config)
    parallel_model = torch.nn.DataParallel(model).cuda()

    state = torch.load(args.checkpoint, map_location="cpu")["state_dict"]
    state = {
        key.replace("stereo", "module").replace(
            "feature.embedding", "embedding"
        ): value
        for key, value in state.items()
    }
    parallel_model.load_state_dict(state, strict=True)
    model = parallel_model.module.eval()

    left_paths = sorted(
        (args.keyframe_dir / "data/left_rectified").glob("*.png")
    )[: args.max_frames]
    right_paths = sorted(
        (args.keyframe_dir / "data/right_rectified").glob("*.png")
    )[: args.max_frames]
    if len(left_paths) != args.max_frames or len(right_paths) != args.max_frames:
        raise RuntimeError(
            f"Need {args.max_frames} stereo pairs, got "
            f"left={len(left_paths)} right={len(right_paths)}"
        )

    left_frames = []
    right_frames = []
    native_height = native_width = 0
    for left_path, right_path in zip(left_paths, right_paths):
        pair = []
        for image_path in (left_path, right_path):
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise IOError(f"Could not read {image_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            native_height, native_width = image.shape[:2]
            pair.append(
                torch.from_numpy(np.ascontiguousarray(image))
                .permute(2, 0, 1)
                .float()
                / 255.0
            )
        left_frames.append(pair[0])
        right_frames.append(pair[1])

    input_width = round(native_width * args.input_height / native_height)
    left = F.interpolate(
        torch.stack(left_frames),
        size=(args.input_height, input_width),
        mode="bilinear",
        align_corners=False,
    )
    right = F.interpolate(
        torch.stack(right_frames),
        size=(args.input_height, input_width),
        mode="bilinear",
        align_corners=False,
    )

    predictions = []
    with torch.inference_mode():
        for start in range(0, args.max_frames, args.batch_size):
            output = model(
                left[start : start + args.batch_size].cuda(),
                right[start : start + args.batch_size].cuda(),
                training=False,
            )
            disparity, _, _ = model.upsample_disp_to_gt(
                output, [0, 0, 0, 0]
            )
            predictions.append(disparity.cpu())
    disparity = torch.cat(predictions)
    disparity = F.interpolate(
        disparity,
        size=(native_height, native_width),
        mode="bilinear",
        align_corners=False,
    )
    disparity *= native_width / input_width

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, prediction in enumerate(disparity):
        np.save(
            args.output_dir / f"disparity_{index:05d}.npy",
            prediction[0].numpy().astype(np.float32),
        )
    print(f"Wrote {len(disparity)} RobIA predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
