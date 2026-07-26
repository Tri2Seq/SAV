"""Measure which frozen DEFOM-Stereo component drives endoscopic transfer.

This is a dependency test, not a training-contribution ablation.  The expensive
Depth-Anything encoder is evaluated once per stereo pair; its cached outputs are
then replayed through DEFOM's stereo recurrence under four interventions:

* full: pretrained monocular disparity shape and pretrained features;
* no_features: zero all Depth-Anything features, preserve disparity;
* no_shape: replace disparity by its spatial mean, preserve features;
* no_both: apply both interventions.

The spatial mean preserves DEFOM's image-level disparity magnitude while removing
the monocular shape prior.  No ground truth is used by any intervention.
"""

from __future__ import annotations

import argparse
import json
import sys
from glob import glob
from pathlib import Path
from types import MethodType

import cv2
import numpy as np
import torch


DEFAULT_DEFOM_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/DEFOM-Stereo"
)
DEFAULT_SERV_ROOT = Path(
    "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/SERV-ALL"
)
DISP_SCALE = 256.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--defom_root", type=Path, default=DEFAULT_DEFOM_ROOT)
    parser.add_argument("--serv_root", type=Path, default=DEFAULT_SERV_ROOT)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--valid_iters", type=int, default=32)
    parser.add_argument("--scale_iters", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--mixed_precision", action="store_true")
    return parser.parse_args()


def model_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        dinov2_encoder="vitl",
        idepth_scale=0.5,
        hidden_dims=[128, 128, 128],
        corr_implementation="reg",
        shared_backbone=False,
        corr_levels=2,
        corr_radius=4,
        scale_list=[0.125, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
        scale_corr_radius=2,
        n_downsample=2,
        context_norm="batch",
        n_gru_layers=3,
        mixed_precision=args.mixed_precision,
    )


def load_pair(root: Path, experiment: str, frame_id: str):
    left = cv2.imread(str(root / experiment / "Left_rectified" / f"{frame_id}.png"))
    right = cv2.imread(str(root / experiment / "Right_rectified" / f"{frame_id}.png"))
    raw_disp = cv2.imread(
        str(
            root
            / experiment
            / "Ground_truth_CT"
            / "Disparity"
            / f"{frame_id}.png"
        ),
        cv2.IMREAD_UNCHANGED,
    )
    occ = cv2.imread(
        str(
            root
            / experiment
            / "Ground_truth_CT"
            / "OcclusionL"
            / f"{frame_id}.png"
        )
    )
    if left is None or right is None or raw_disp is None:
        return None
    disp = raw_disp.astype(np.float32) / DISP_SCALE
    valid = disp > 0
    if occ is not None:
        valid &= occ.max(axis=2) < 40
    left = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
    right = cv2.cvtColor(right, cv2.COLOR_BGR2RGB)
    return left, right, disp, valid


def intervene(encoded, remove_features: bool, remove_shape: bool):
    d_features, left_feature, right_feature, mono_disp = encoded
    if remove_features:
        d_features = [torch.zeros_like(feature) for feature in d_features]
        left_feature = torch.zeros_like(left_feature)
        right_feature = torch.zeros_like(right_feature)
    if remove_shape:
        mean_disp = mono_disp.mean(dim=(-2, -1), keepdim=True)
        mono_disp = mean_disp.expand_as(mono_disp)
    return d_features, left_feature, right_feature, mono_disp


def summarize(frame_rows):
    result = {}
    for variant in frame_rows[0]["metrics"]:
        rows = [frame["metrics"][variant] for frame in frame_rows]
        result[variant] = {
            key: float(np.mean([row[key] for row in rows]))
            for key in ("epe", "bad1", "bad2")
        }
    return result


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.defom_root))
    sys.path.insert(0, str(args.defom_root / "core"))

    from core.defom_stereo import DEFOMStereo
    from core.utils.utils import InputPadder, get_danv2_io_size

    device = torch.device("cuda")
    model = DEFOMStereo(model_args(args))
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint.get("model", checkpoint), strict=True)
    model.to(device).eval()

    items = []
    for experiment in ("Experiment_1", "Experiment_2"):
        pattern = args.serv_root / experiment / "Left_rectified" / "*.png"
        for path in sorted(glob(str(pattern))):
            items.append((experiment, Path(path).stem))
    if args.limit > 0:
        items = items[: args.limit]

    variants = {
        "full": (False, False),
        "no_features": (True, False),
        "no_shape": (False, True),
        "no_both": (True, True),
    }
    frame_rows = []

    for experiment, frame_id in items:
        sample = load_pair(args.serv_root, experiment, frame_id)
        if sample is None:
            continue
        left, right, gt, valid = sample
        images = []
        for image in (left, right):
            tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float()
            images.append(tensor.unsqueeze(0).to(device))
        padder = InputPadder(images[0].shape, divis_by=32)
        image1, image2 = padder.pad(*images)

        with torch.inference_mode():
            normalized = [
                ((image - model.mean) / model.std).contiguous()
                for image in (image1, image2)
            ]
            io_sizes = get_danv2_io_size(
                image1.shape[-2], image1.shape[-1], model.args.n_downsample
            )
            encoded = model.defomencoder(normalized, io_sizes)
            original_forward = model.defomencoder.forward

            metrics = {}
            for variant, (remove_features, remove_shape) in variants.items():
                replay = intervene(encoded, remove_features, remove_shape)

                def cached_forward(_module, _images, _sizes, value=replay):
                    return value

                model.defomencoder.forward = MethodType(
                    cached_forward, model.defomencoder
                )
                prediction = model(
                    image1,
                    image2,
                    iters=args.valid_iters,
                    scale_iters=args.scale_iters,
                    test_mode=True,
                )
                prediction = padder.unpad(prediction)[0, 0].float().cpu().numpy()
                error = np.abs(prediction - gt)
                values = error[valid]
                metrics[variant] = {
                    "epe": float(values.mean()),
                    "bad1": float((values > 1.0).mean() * 100.0),
                    "bad2": float((values > 2.0).mean() * 100.0),
                }

            model.defomencoder.forward = original_forward

        frame_rows.append(
            {"experiment": experiment, "frame_id": frame_id, "metrics": metrics}
        )
        full = metrics["full"]
        print(
            f"{experiment}/{frame_id}: full EPE={full['epe']:.3f}, "
            f"no-shape={metrics['no_shape']['epe']:.3f}, "
            f"no-features={metrics['no_features']['epe']:.3f}"
        )

    output = {
        "checkpoint": str(args.checkpoint),
        "config": {
            "valid_iters": args.valid_iters,
            "scale_iters": args.scale_iters,
            "num_frames": len(frame_rows),
        },
        "aggregate": summarize(frame_rows),
        "frames": frame_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output["aggregate"], indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
