"""Run an OpenStereo IGEV checkpoint on rectified stereo pairs."""

from __future__ import annotations

import argparse
import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


OPENSTEREO_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/OpenStereo"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left_dir", type=Path, required=True)
    parser.add_argument("--right_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--valid_iters", type=int, default=32)
    parser.add_argument("--max_disp", type=int, default=384)
    parser.add_argument("--save_posterior", action="store_true")
    parser.add_argument("--save_input_resolution", action="store_true")
    parser.add_argument("--posterior_topk", type=int, default=8)
    return parser.parse_args()


def load_image(path: Path) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Could not read {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return (
        torch.from_numpy(np.ascontiguousarray(image))
        .permute(2, 0, 1)
        .float()
        .unsqueeze(0)
        .cuda()
    )


def main() -> None:
    args = parse_args()
    package_paths = {
        "stereo": OPENSTEREO_ROOT / "stereo",
        "stereo.modeling": OPENSTEREO_ROOT / "stereo/modeling",
        "stereo.modeling.models": OPENSTEREO_ROOT / "stereo/modeling/models",
        "stereo.modeling.models.igev": (
            OPENSTEREO_ROOT / "stereo/modeling/models/igev"
        ),
    }
    for name, path in package_paths.items():
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package
    IGEVStereo = importlib.import_module(
        "stereo.modeling.models.igev.igev_stereo"
    ).IGEVStereo

    config = SimpleNamespace(
        MAX_DISP=args.max_disp,
        HIDDEN_DIMS=[128, 128, 128],
        N_GRU_LAYERS=3,
        N_DOWNSAMPLE=2,
        SLOW_FAST_GRU=True,
        CORR_LEVELS=2,
        CORR_RADIUS=4,
        TRAIN_ITERS=22,
        VALID_ITERS=args.valid_iters,
    )
    extractor = importlib.import_module(
        "stereo.modeling.models.igev.extractor"
    )
    create_model = extractor.timm.create_model

    def create_compatible_model(*model_args, **model_kwargs):
        model = create_model(*model_args, **model_kwargs)
        if not hasattr(model, "act1"):
            model.act1 = nn.Identity()
        return model

    extractor.timm.create_model = create_compatible_model
    try:
        model = IGEVStereo(config)
    finally:
        extractor.timm.create_model = create_model
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    state = checkpoint.get("model_state", checkpoint)
    state = {name: value for name, value in state.items() if not name.startswith("_teacher.")}
    model.load_state_dict(state, strict=True)
    model.cuda().eval()
    classifier_output = {}
    if args.save_posterior:
        model.classifier.register_forward_hook(
            lambda _module, _inputs, output: classifier_output.update(
                logits=output.detach()
            )
        )

    left_paths = sorted(args.left_dir.glob("*.png"))[: args.max_frames]
    right_paths = sorted(args.right_dir.glob("*.png"))[: args.max_frames]
    if not left_paths or len(left_paths) != len(right_paths):
        raise RuntimeError(
            f"Pair count mismatch: left={len(left_paths)} right={len(right_paths)}"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for index, (left_path, right_path) in enumerate(zip(left_paths, right_paths)):
            image1 = load_image(left_path)
            image2 = load_image(right_path)
            native_height, native_width = image1.shape[-2:]
            input_width = round(native_width * args.input_height / native_height)
            image1 = F.interpolate(
                image1,
                size=(args.input_height, input_width),
                mode="bilinear",
                align_corners=False,
            )
            image2 = F.interpolate(
                image2,
                size=(args.input_height, input_width),
                mode="bilinear",
                align_corners=False,
            )
            pad_height = (-args.input_height) % 32
            pad_width = (-input_width) % 32
            image1 = F.pad(image1, (0, pad_width, 0, pad_height), mode="replicate")
            image2 = F.pad(image2, (0, pad_width, 0, pad_height), mode="replicate")
            disparity = model({"left": image1, "right": image2})["disp_pred"]
            if args.save_posterior:
                logits = classifier_output["logits"].squeeze(1).float()
                probability = logits.softmax(dim=1)
                top_probability, top_disparity = probability.topk(
                    min(args.posterior_topk, probability.shape[1]), dim=1
                )
                entropy = -(
                    probability * probability.clamp_min(1e-8).log()
                ).sum(dim=1, keepdim=True)
                entropy /= np.log(probability.shape[1])
                margin = (
                    top_probability[:, :1] - top_probability[:, 1:2]
                )
                posterior_maps = torch.cat(
                    (top_disparity.float(), entropy, margin), dim=1
                )
                posterior_maps = F.interpolate(
                    posterior_maps,
                    size=(native_height, native_width),
                    mode="bilinear",
                    align_corners=False,
                )
                posterior_maps[:, : top_disparity.shape[1]] *= (
                    4.0 * native_width / input_width
                )
                np.savez_compressed(
                    args.output_dir / f"posterior_{index:05d}.npz",
                    top_disparity=posterior_maps[
                        0, : top_disparity.shape[1]
                    ].cpu().numpy().astype(np.float32),
                    top_probability=F.interpolate(
                        top_probability,
                        size=(native_height, native_width),
                        mode="bilinear",
                        align_corners=False,
                    )[0].cpu().numpy().astype(np.float32),
                    entropy=posterior_maps[
                        0, top_disparity.shape[1]
                    ].cpu().numpy().astype(np.float32),
                    margin=posterior_maps[
                        0, top_disparity.shape[1] + 1
                    ].cpu().numpy().astype(np.float32),
                )
            disparity = disparity[..., : args.input_height, :input_width].float()
            if not args.save_input_resolution:
                disparity = F.interpolate(
                    disparity,
                    size=(native_height, native_width),
                    mode="bilinear",
                    align_corners=False,
                )
                disparity *= native_width / input_width
            np.save(
                args.output_dir / f"disparity_{index:05d}.npy",
                disparity[0, 0].cpu().numpy().astype(np.float32),
            )
            print(f"{index + 1}/{len(left_paths)} {left_path.name}", flush=True)


if __name__ == "__main__":
    main()
