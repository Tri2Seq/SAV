"""Estimate stereo-scale temporal motion with Endo-FASt3r RGB pose priors."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import PIL.Image
import torch
from torchvision import transforms

from estimate_endodav_rgb_poses import fit_translation_scale


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframe_dir", type=Path, required=True)
    parser.add_argument("--prediction_dir", type=Path, required=True)
    parser.add_argument("--endo_root", type=Path, required=True)
    parser.add_argument("--base_weights", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--adapter_weights", type=Path)
    parser.add_argument("--natural", action="store_true")
    parser.add_argument("--head_weights", type=Path)
    parser.add_argument("--endodav_root", type=Path, required=True)
    parser.add_argument("--endodav_weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--ratio", type=float, default=0.75)
    parser.add_argument("--max_reprojection", type=float, default=3.0)
    parser.add_argument("--frame_gap", type=int, default=1)
    parser.add_argument("--pose_size", type=int, choices=(224, 512), default=512)
    return parser.parse_args()


def load_rgb(
    path: Path, size: tuple[int, int], pose_size: int
) -> tuple[np.ndarray, torch.Tensor]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Could not read {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return small, prepare_pose_image(image, pose_size)


def prepare_pose_image(image: np.ndarray, size: int = 512) -> torch.Tensor:
    pil = PIL.Image.fromarray(image)
    width, height = pil.size
    scale = size / (min(width, height) if size == 224 else max(width, height))
    resized = pil.resize(
        (round(width * scale), round(height * scale)), PIL.Image.Resampling.LANCZOS
    )
    width, height = resized.size
    if size == 224:
        crop_width = crop_height = 224
    else:
        crop_width = width // 16 * 16
        crop_height = height // 16 * 16
    left = (width - crop_width) // 2
    top = (height - crop_height) // 2
    resized = resized.crop((left, top, left + crop_width, top + crop_height))
    normalize = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    return normalize(resized)


def main() -> None:
    args = parse_args()
    cv2.setRNGSeed(0)
    sys.path.insert(0, str(args.endo_root))
    if args.natural:
        from reloc3r.reloc3r_relpose import load_model
        model = load_model(str(args.base_weights), img_size=512, device="cuda")
        if args.head_weights is not None:
            model.pose_head.load_state_dict(torch.load(
                args.head_weights, map_location="cpu", weights_only=False
            ))
    else:
        if args.weights is None and args.adapter_weights is None:
            raise ValueError("--weights or --adapter_weights is required without --natural")
        from networks.endo_fast3r_pose import Reloc3rX
        model = Reloc3rX(str(args.base_weights))
        if args.adapter_weights is not None:
            state = torch.load(
                args.adapter_weights, map_location="cpu", weights_only=False
            )
            model.load_state_dict(state, strict=False)
        else:
            state = torch.load(args.weights, map_location="cpu", weights_only=False)
            missing, unexpected = model.load_state_dict(state, strict=False)
            loaded = len(model.state_dict()) - len(missing)
            if unexpected or loaded < 0.95 * len(model.state_dict()):
                raise RuntimeError(
                    f"Endo-FASt3r pose load mismatch: loaded={loaded}, "
                    f"missing={len(missing)}, unexpected={len(unexpected)}"
                )
    model.cuda().eval()

    sys.path.insert(0, str(args.endodav_root))
    import models.decoders as decoders
    import models.encoders as encoders

    intrinsics_encoder = encoders.ResnetEncoder(18, False, 2)
    intrinsics_decoder = decoders.PoseDecoder(
        intrinsics_encoder.num_ch_enc, 1, 2
    )
    intrinsics_head = decoders.IntrinsicsHead(intrinsics_encoder.num_ch_enc)
    intrinsics_encoder.load_state_dict(torch.load(
        args.endodav_weights / "pose_encoder.pth",
        map_location="cpu", weights_only=False,
    ))
    intrinsics_head.load_state_dict(torch.load(
        args.endodav_weights / "intrinsics_head.pth",
        map_location="cpu", weights_only=False,
    ))
    intrinsics_decoder.load_state_dict(torch.load(
        args.endodav_weights / "pose.pth",
        map_location="cpu", weights_only=False,
    ))
    intrinsics_encoder.cuda().eval()
    intrinsics_decoder.cuda().eval()
    intrinsics_head.cuda().eval()

    paths = sorted((args.keyframe_dir / "data/left_rectified").glob("*.png"))[
        : args.max_frames
    ]
    images, tensors = zip(
        *(load_rgb(path, (args.width, args.height), args.pose_size) for path in paths)
    )
    disparities = []
    for index in range(len(paths)):
        disparity = np.load(
            args.prediction_dir / f"disparity_{index:05d}.npy"
        ).astype(np.float32).squeeze()
        native_width = disparity.shape[1]
        disparity = cv2.resize(
            disparity, (args.width, args.height), interpolation=cv2.INTER_LINEAR
        )
        disparities.append(disparity * args.width / native_width)

    steps = np.repeat(np.eye(4)[None], len(paths), axis=0)
    poses = steps.copy()
    intrinsics = np.repeat(np.eye(3)[None], len(paths), axis=0)
    valid = np.zeros(len(paths), dtype=bool)
    valid[0] = True
    source_indices = np.zeros(len(paths), dtype=np.int32)
    rows = []
    inference_seconds = []
    with torch.inference_mode():
        for index in range(1, len(paths)):
            source = max(0, index - args.frame_gap)
            source_indices[index] = source
            view_source = {"img": tensors[source][None].cuda()}
            view_current = {"img": tensors[index][None].cuda()}
            torch.cuda.synchronize()
            start = time.perf_counter()
            output, _ = model(view_source, view_current)
            torch.cuda.synchronize()
            inference_seconds.append(time.perf_counter() - start)
            pair = torch.cat((
                torch.from_numpy(np.ascontiguousarray(images[index])).permute(2, 0, 1),
                torch.from_numpy(np.ascontiguousarray(images[source])).permute(2, 0, 1),
            ))[None].float().div_(255.0).cuda()
            features = intrinsics_encoder(pair)
            _, _, intrinsics_features = intrinsics_decoder([features])
            camera = intrinsics_head(
                intrinsics_features, args.width, args.height
            )[0, :3, :3].cpu().numpy().astype(np.float64)
            intrinsics[index] = camera
            # Reloc3r returns the second camera in the first-camera coordinate frame.
            current_to_source = output["pose"][0].cpu().numpy().astype(np.float64)
            transform = np.linalg.inv(current_to_source)
            scale, matches, inliers, error, positive = fit_translation_scale(
                images[source],
                images[index],
                disparities[source],
                camera,
                transform[:3, :3],
                transform[:3, 3],
                args.ratio,
                args.max_reprojection,
            )
            accepted = inliers >= 12 and positive >= 0.95 and np.isfinite(scale)
            if accepted:
                transform[:3, 3] *= scale
                steps[index] = transform
                poses[index] = transform @ poses[source]
                valid[index] = valid[source]
            else:
                poses[index] = poses[index - 1]
            rows.append(
                {
                    "index": index,
                    "translation_scale": scale,
                    "matches": matches,
                    "inliers": inliers,
                    "median_reprojection_px": error,
                    "positive_depth_fraction": positive,
                    "accepted": bool(accepted),
                }
            )
            print(
                f"{index:04d} matches={matches} inliers={inliers} "
                f"reprojection={error:.3f} scale={scale:.5g} accepted={accepted}",
                flush=True,
            )

    intrinsics[0] = intrinsics[1] if len(paths) > 1 else np.eye(3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        poses=poses,
        steps=steps,
        source_indices=source_indices,
        intrinsics=intrinsics,
        valid=valid,
        frame_names=np.asarray([path.name for path in paths]),
        diagnostics=np.asarray(json.dumps(rows)),
        input_contract=np.asarray(
            "stereo RGB video only; learned intrinsics and RGB-disparity motion"
        ),
        network_size=np.asarray(tensors[0].shape[-2:]),
        inference_seconds=np.asarray(inference_seconds),
        checkpoint_protocol=np.asarray(
            "natural-image Reloc3r" if args.natural else
            "d1-d5 geometry-supervised adapter" if args.adapter_weights else
            "contaminated upper bound: official Endo-FASt3r train split includes d6-d9"
        ),
    )


if __name__ == "__main__":
    main()
