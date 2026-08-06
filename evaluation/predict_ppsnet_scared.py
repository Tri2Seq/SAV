"""Run the released C3VD PPSNet on SCARED left RGB frames."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ppsnet_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--output_root", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    return parser.parse_args()


def load_models(root: Path, checkpoint_path: Path):
    sys.path.insert(0, str(root))
    from modules.PPSNet import PPSNet_Backbone, PPSNet_Refinement

    model = PPSNet_Backbone(
        {
            "encoder": "vits",
            "features": 64,
            "out_channels": [48, 96, 192, 384],
            "use_bn": False,
            "use_clstoken": False,
        }
    )
    refiner = PPSNet_Refinement(1, 384)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    for module, key in (
        (model, "student_state_dict"),
        (refiner, "refiner_state_dict"),
    ):
        state = {
            name[7:] if name.startswith("module.") else name: value
            for name, value in checkpoint[key].items()
        }
        module.load_state_dict(state, strict=True)
    return model.cuda().eval(), refiner.cuda().eval()


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    model, refiner = load_models(args.ppsnet_root, args.checkpoint)
    sys.path.insert(0, str(args.ppsnet_root))
    from utils.optical_flow_funs import get_camera_pixel_directions

    intrinsics = torch.eye(3, device="cuda")[None]
    directions = get_camera_pixel_directions(
        (518, 518), intrinsics, normalized_intrinsics=True
    )
    light_position = torch.zeros((1, 3), device="cuda")
    light_direction = torch.tensor([[0.0, 0.0, 1.0]], device="cuda")
    mu = torch.zeros(1, device="cuda")

    for clip in args.clips:
        dataset, keyframe = clip.lower().split("k")
        source = (
            args.data_root
            / f"dataset_{int(dataset[1:])}"
            / f"keyframe_{int(keyframe)}"
            / "data/left_rectified"
        )
        paths = sorted(source.glob("*.png"))[: args.max_frames]
        output = args.output_root / clip
        output.mkdir(parents=True, exist_ok=True)
        for index, path in enumerate(paths):
            image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            native_shape = image.shape[:2]
            tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
            tensor = tensor.float().cuda()[None] / 255.0
            tensor = F.interpolate(
                tensor, size=(518, 518), mode="bilinear", align_corners=False
            )
            disparity, rgb_features, pps_features = model(
                tensor,
                directions,
                light_position,
                light_direction,
                mu,
                intrinsics,
            )
            refined = refiner(rgb_features, pps_features, disparity)[None]
            refined = F.interpolate(
                refined, size=native_shape, mode="bilinear", align_corners=False
            )[0]
            np.save(
                output / f"disparity_{index:05d}.npy",
                refined.float().cpu().numpy(),
            )
        print(clip, len(paths), flush=True)


if __name__ == "__main__":
    main()
