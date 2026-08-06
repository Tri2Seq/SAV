"""Run PromptStereo with a small adapted parameter delta."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from accelerate import load_checkpoint_and_dispatch
from hydra.utils import instantiate
from omegaconf import OmegaConf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--keyframe_dir", type=Path)
    source.add_argument("--keyframe_root", type=Path)
    parser.add_argument("--prompt_root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--depth_checkpoint", type=Path, required=True)
    parser.add_argument("--delta", type=Path)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--max_disp", type=int, default=576)
    parser.add_argument("--valid_iters", type=int, default=32)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--anchor_updates_dir", type=Path)
    return parser.parse_args()


def load_image(path: Path, height: int) -> tuple[torch.Tensor, tuple[int, int]]:
    image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    native_size = image.shape[:2]
    width = round(native_size[1] * height / native_size[0])
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    return (
        torch.from_numpy(np.ascontiguousarray(image))
        .permute(2, 0, 1)
        .float()[None],
        native_size,
    )


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.prompt_root))
    from util.padder import InputPadder

    config = OmegaConf.load(args.prompt_root / "config/model/promptstereo.yaml")
    config.instance.cfg.gwc_max_disp = args.max_disp
    config.instance.cfg.pretrained_model.checkpoint = str(args.depth_checkpoint)
    model = instantiate(config.instance)
    model = load_checkpoint_and_dispatch(
        model, str(args.checkpoint), strict=True
    )
    if args.delta is not None:
        delta = torch.load(
            args.delta, map_location="cpu", weights_only=True
        )["model"]
        _, unexpected = model.load_state_dict(delta, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected delta keys: {unexpected}")
    model = model.cuda().eval()

    keyframe_dirs = (
        [args.keyframe_dir]
        if args.keyframe_dir is not None
        else sorted(args.keyframe_root.glob("d*k*"))
    )
    with torch.inference_mode():
        for keyframe_dir in keyframe_dirs:
            output_dir = (
                args.output_dir
                if args.keyframe_dir is not None
                else args.output_dir / keyframe_dir.name
            )
            output_dir.mkdir(parents=True, exist_ok=True)
            left_paths = sorted(
                (keyframe_dir / "data/left_rectified").glob("*.png")
            )[: args.max_frames]
            right_paths = sorted(
                (keyframe_dir / "data/right_rectified").glob("*.png")
            )[: args.max_frames]
            for index, (left_path, right_path) in enumerate(
                zip(left_paths, right_paths)
            ):
                output_path = output_dir / f"disparity_{index:05d}.npy"
                if output_path.exists():
                    continue
                left, native_size = load_image(left_path, args.input_height)
                right, _ = load_image(right_path, args.input_height)
                input_width = left.shape[-1]
                padder = InputPadder(left.shape, divis_by=32)
                left, right = padder.pad(left.cuda(), right.cuda())
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if index == 0 and args.anchor_updates_dir is not None:
                        _, updates = model(
                            left, right, args.valid_iters, test_mode=False
                        )
                        disparity = updates[-1]
                    else:
                        updates = None
                        disparity = model(
                            left, right, args.valid_iters, test_mode=True
                        )
                disparity = padder.unpad(disparity.float())
                disparity = F.interpolate(
                    disparity,
                    size=native_size,
                    mode="bilinear",
                    align_corners=False,
                )
                disparity *= native_size[1] / input_width
                np.save(
                    output_path,
                    disparity[0, 0].cpu().numpy().astype(np.float32),
                )
                if updates is not None:
                    update_dir = (
                        args.anchor_updates_dir
                        if args.keyframe_dir is not None
                        else args.anchor_updates_dir / keyframe_dir.name
                    )
                    update_dir.mkdir(parents=True, exist_ok=True)
                    for update_index, update in enumerate(updates[-5:]):
                        update = padder.unpad(update.float())
                        update = F.interpolate(
                            update,
                            size=native_size,
                            mode="bilinear",
                            align_corners=False,
                        )
                        update *= native_size[1] / input_width
                        np.save(
                            update_dir / f"update_{update_index:02d}.npy",
                            update[0, 0].cpu().numpy().astype(np.float32),
                        )
                print(
                    f"{keyframe_dir.name} "
                    f"{index + 1}/{len(left_paths)}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
