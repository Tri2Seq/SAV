"""Run the official NeurIPS 2025 PPMStereo model on a SCARED sequence."""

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
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ppmstereo_root", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--kernel_size", type=int, default=20)
    parser.add_argument("--valid_iters", type=int, default=20)
    parser.add_argument("--anchor_updates_dir", type=Path)
    parser.add_argument("--reverse", action="store_true")
    return parser.parse_args()


def load_image(path: Path, height: int) -> tuple[torch.Tensor, tuple[int, int]]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Could not read {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    native_size = image.shape[:2]
    width = round(native_size[1] * height / native_size[0])
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float()
    return tensor, native_size


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.ppmstereo_root))

    import models.core.ppmstereo as ppmstereo_module

    if not hasattr(ppmstereo_module, "flash_attn_func"):
        def flash_attn_func(query, key, value, **kwargs):
            query = query.permute(0, 2, 1, 3)
            key = key.permute(0, 2, 1, 3)
            value = value.permute(0, 2, 1, 3)
            output = F.scaled_dot_product_attention(
                query,
                key,
                value,
                dropout_p=kwargs.get("dropout_p", 0.0),
                is_causal=kwargs.get("causal", False),
                scale=kwargs.get("softmax_scale"),
            )
            return output.permute(0, 2, 1, 3)

        ppmstereo_module.flash_attn_func = flash_attn_func

    PPMStereo = ppmstereo_module.PPMStereo

    model = PPMStereo(
        mixed_precision=True,
        num_frames=5,
        attention_type="self_stereo_temporal_update_time_update_space",
        use_3d_update_block=True,
        different_update_blocks=True,
        use_convex_3d=True,
    )
    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    state = checkpoint.get("model", checkpoint)
    model.load_state_dict(state, strict=True)
    model = model.cuda().eval()

    left_paths = sorted(
        (args.keyframe_dir / "data/left_rectified").glob("*.png")
    )[: args.max_frames]
    right_paths = sorted(
        (args.keyframe_dir / "data/right_rectified").glob("*.png")
    )[: args.max_frames]
    left, native_sizes = zip(
        *(load_image(path, args.input_height) for path in left_paths)
    )
    right = [load_image(path, args.input_height)[0] for path in right_paths]
    video = torch.stack(
        [torch.stack(left, dim=0), torch.stack(right, dim=0)], dim=1
    )
    if args.reverse:
        video = video.flip(0)

    with torch.inference_mode():
        if args.anchor_updates_dir is None:
            disparity = model.forward_batch_test(
                {"stereo_video": video},
                kernel_size=args.kernel_size,
                iters=args.valid_iters,
            )["disparity"]
            updates = None
        else:
            left = video[:, 0]
            right = video[:, 1]
            from models.core.utils.utils import InputPadder

            padder = InputPadder(left.shape, divis_by=32)
            left, right = padder.pad(left, right)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                updates, _ = model(
                    left[None].cuda(),
                    right[None].cuda(),
                    iters=args.valid_iters,
                    test_mode=False,
                )
            disparity = padder.unpad(updates[-1, 0]).abs().cpu()
    if args.reverse:
        disparity = disparity.flip(0)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, prediction in enumerate(disparity):
        height, width = native_sizes[index]
        prediction = F.interpolate(
            prediction[None],
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        prediction *= width / video.shape[-1]
        np.save(
            args.output_dir / f"disparity_{index:05d}.npy",
            prediction[0, 0].numpy().astype(np.float32),
        )
    if updates is not None:
        args.anchor_updates_dir.mkdir(parents=True, exist_ok=True)
        input_width = video.shape[-1]
        native_height, native_width = native_sizes[0]
        for update_index, update in enumerate(updates[-5:, 0, 0]):
            update = padder.unpad(update[None].float()).abs().cpu()
            update = F.interpolate(
                update,
                size=(native_height, native_width),
                mode="bilinear",
                align_corners=False,
            )
            update *= native_width / input_width
            np.save(
                args.anchor_updates_dir / f"update_{update_index:02d}.npy",
                update[0, 0].numpy().astype(np.float32),
            )


if __name__ == "__main__":
    main()
