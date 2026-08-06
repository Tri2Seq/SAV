"""Adapt the Reloc3r pose head with d1--5 stereo geometry supervision."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from estimate_endodav_rgb_poses import estimate_pnp_pose
from estimate_endo_fast3r_rgb_poses import prepare_pose_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("cache", "train", "train_adapter"))
    parser.add_argument("--data_root", type=Path)
    parser.add_argument("--endo_root", type=Path, required=True)
    parser.add_argument("--base_weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache_glob")
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--pairs_per_clip", type=int, default=16)
    parser.add_argument("--pair_mode", choices=("consecutive", "anchor"), default="consecutive")
    parser.add_argument("--max_pair_gap", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def scaled_camera(keyframe_dir: Path, width: int, height: int) -> np.ndarray:
    calibration = json.loads((keyframe_dir / "stereo_calib.json").read_text())
    projection = np.asarray(calibration["P1"]["data"], dtype=np.float64).reshape(3, 4)
    native = cv2.imread(
        str(sorted((keyframe_dir / "data/left_rectified").glob("*.png"))[0])
    )
    camera = projection[:, :3].copy()
    camera[0] *= width / native.shape[1]
    camera[1] *= height / native.shape[0]
    return camera


def load_pair(
    paths: list[Path], disparity_paths: list[Path], source: int, target: int
):
    native_0 = cv2.cvtColor(cv2.imread(str(paths[source])), cv2.COLOR_BGR2RGB)
    native_1 = cv2.cvtColor(cv2.imread(str(paths[target])), cv2.COLOR_BGR2RGB)
    width, height = 320, 256
    image_0 = cv2.resize(native_0, (width, height), interpolation=cv2.INTER_AREA)
    image_1 = cv2.resize(native_1, (width, height), interpolation=cv2.INTER_AREA)
    disparity = cv2.imread(
        str(disparity_paths[source]), cv2.IMREAD_UNCHANGED
    ).astype(np.float32) / 128.0
    native_width = disparity.shape[1]
    disparity = cv2.resize(disparity, (width, height), interpolation=cv2.INTER_LINEAR)
    disparity *= width / native_width
    return native_0, native_1, image_0, image_1, disparity


def cache_features(args: argparse.Namespace) -> None:
    if args.data_root is None:
        raise ValueError("--data_root is required for cache")
    sys.path.insert(0, str(args.endo_root))
    from reloc3r.reloc3r_relpose import load_model

    model = load_model(str(args.base_weights), img_size=512, device="cuda")
    clips = []
    for dataset_id in range(1, 6):
        clips.extend(sorted((args.data_root / f"dataset_{dataset_id}").glob("keyframe_*")))
    clips = [
        clip for clip in clips
        if len(list((clip / "data/left_rectified").glob("*.png"))) > 2
    ]
    samples = []
    for clip in clips:
        paths = sorted((clip / "data/left_rectified").glob("*.png"))
        disparity_paths = sorted((clip / "data/disparity").glob("*.png"))
        count = min(len(paths), len(disparity_paths))
        last_target = min(count - 1, args.max_pair_gap or count - 1)
        targets = np.unique(np.linspace(1, last_target, args.pairs_per_clip).astype(int))
        for target in targets:
            source = 0 if args.pair_mode == "anchor" else int(target) - 1
            samples.append((clip, paths, disparity_paths, source, int(target)))
    samples = samples[args.shard_id::args.num_shards]

    features, targets, names = [], [], []
    with torch.inference_mode():
        for sample_index, (clip, paths, disparity_paths, source, target) in enumerate(samples):
            native_0, native_1, image_0, image_1, disparity = load_pair(
                paths, disparity_paths, source, target
            )
            camera = scaled_camera(clip, 320, 256)
            try:
                transform, _, inliers, error, positive = estimate_pnp_pose(
                    image_0, image_1, disparity, camera, "sift", 0.75, 24, 2.0
                )
            except IndexError:
                continue
            if inliers < 24 or error > 2.0 or positive < 0.95:
                continue
            view_0 = {"img": prepare_pose_image(native_0)[None].cuda()}
            view_1 = {"img": prepare_pose_image(native_1)[None].cuda()}
            _, decoded = model(view_0, view_1)
            features.append(decoded.cpu().half())
            targets.append(torch.from_numpy(np.linalg.inv(transform)).float()[None])
            names.append(f"{clip.parent.name}/{clip.name}/{source}-{target}")
            print(
                f"{sample_index + 1:04d}/{len(samples):04d} accepted={len(features):04d} "
                f"inliers={inliers} error={error:.3f}", flush=True
            )
    if not features:
        raise RuntimeError("No valid geometry-supervised pairs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "features": torch.cat(features),
            "targets": torch.cat(targets),
            "names": names,
            "image_shape": [view_1["img"].shape[-2], view_1["img"].shape[-1]],
        },
        args.output,
    )


def train_head(args: argparse.Namespace) -> None:
    if not args.cache_glob:
        raise ValueError("--cache_glob is required for train")
    sys.path.insert(0, str(args.endo_root))
    from reloc3r.reloc3r_relpose import load_model

    paths = [Path(path) for path in sorted(glob.glob(args.cache_glob))]
    caches = [torch.load(path, map_location="cpu", weights_only=False) for path in paths]
    features = torch.cat([cache["features"] for cache in caches])
    targets = torch.cat([cache["targets"] for cache in caches])
    image_shape = caches[0]["image_shape"]
    model = load_model(str(args.base_weights), img_size=512, device="cuda")
    head = model.pose_head.train()
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(0)
    args.output.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        permutation = torch.randperm(len(features), generator=generator)
        losses = []
        for start in range(0, len(features), args.batch_size):
            indices = permutation[start:start + args.batch_size]
            feature = features[indices].cuda().float()
            target = targets[indices].cuda()
            prediction = head([feature], image_shape)["pose"]
            rotation_loss = F.mse_loss(prediction[:, :3, :3], target[:, :3, :3])
            direction_loss = 1.0 - F.cosine_similarity(
                prediction[:, :3, 3], target[:, :3, 3], dim=1
            ).mean()
            loss = rotation_loss + direction_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        torch.save(head.state_dict(), args.output / f"pose_head_epoch_{epoch}.pth")
        print(f"epoch={epoch} loss={np.mean(losses):.6f}", flush=True)


def prepare_training_image(image: np.ndarray) -> torch.Tensor:
    height, width = image.shape[:2]
    scale = 224.0 / min(height, width)
    resized = cv2.resize(
        image, (round(width * scale), round(height * scale)),
        interpolation=cv2.INTER_AREA,
    )
    top = (resized.shape[0] - 224) // 2
    left = (resized.shape[1] - 224) // 2
    crop = resized[top:top + 224, left:left + 224]
    return torch.from_numpy(np.ascontiguousarray(crop)).permute(2, 0, 1).float().div_(127.5).sub_(1.0)


def train_adapter(args: argparse.Namespace) -> None:
    if args.data_root is None or not args.cache_glob:
        raise ValueError("--data_root and --cache_glob are required for train_adapter")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group("nccl")
    sys.path.insert(0, str(args.endo_root))
    from networks.endo_fast3r_pose import Reloc3rX

    paths = [Path(path) for path in sorted(glob.glob(args.cache_glob))]
    caches = [torch.load(path, map_location="cpu", weights_only=False) for path in paths]
    names = sum((cache["names"] for cache in caches), [])
    targets = torch.cat([cache["targets"] for cache in caches])
    model = Reloc3rX(str(args.base_weights)).cuda()
    if args.resume is not None:
        model.load_state_dict(torch.load(
            args.resume, map_location="cpu", weights_only=False
        ), strict=False)
    for parameter in model.parameters():
        parameter.requires_grad = False
    for name, parameter in model.named_parameters():
        if "lora_" in name or "weight_m" in name or name.startswith("pose_head."):
            parameter.requires_grad = True
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=1e-4)
    if world_size > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], broadcast_buffers=False
        )
    args.output.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        generator = torch.Generator().manual_seed(epoch)
        order = torch.randperm(len(names), generator=generator).tolist()
        total = int(np.ceil(len(order) / world_size)) * world_size
        order += order[:total - len(order)]
        local_order = order[rank::world_size]
        losses = []
        for start in range(0, len(local_order), args.batch_size):
            indices = local_order[start:start + args.batch_size]
            images_0, images_1 = [], []
            for index in indices:
                dataset, keyframe, frame = names[index].split("/")
                paths_rgb = sorted(
                    (args.data_root / dataset / keyframe / "data/left_rectified").glob("*.png")
                )
                frame = int(frame)
                image_0 = cv2.cvtColor(cv2.imread(str(paths_rgb[frame])), cv2.COLOR_BGR2RGB)
                image_1 = cv2.cvtColor(cv2.imread(str(paths_rgb[frame + 1])), cv2.COLOR_BGR2RGB)
                images_0.append(prepare_training_image(image_0))
                images_1.append(prepare_training_image(image_1))
            view_0 = {"img": torch.stack(images_0).cuda(non_blocking=True)}
            view_1 = {"img": torch.stack(images_1).cuda(non_blocking=True)}
            target = targets[indices].cuda(non_blocking=True)
            prediction, _ = model(view_0, view_1)
            prediction = prediction["pose"]
            rotation_loss = F.mse_loss(prediction[:, :3, :3], target[:, :3, :3])
            direction_loss = 1.0 - F.cosine_similarity(
                prediction[:, :3, 3], target[:, :3, 3], dim=1
            ).mean()
            loss = rotation_loss + direction_loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        mean_loss = torch.tensor(np.mean(losses), device="cuda")
        if world_size > 1:
            dist.all_reduce(mean_loss)
            mean_loss /= world_size
        if rank == 0:
            module = model.module if world_size > 1 else model
            state = {
                name: value.detach().cpu()
                for name, value in module.state_dict().items()
                if "lora_" in name or "weight_m" in name or name.startswith("pose_head.")
            }
            torch.save(state, args.output / f"adapter_epoch_{epoch}.pth")
            print(f"epoch={epoch} loss={mean_loss.item():.6f}", flush=True)
    if world_size > 1:
        dist.destroy_process_group()


def main() -> None:
    args = parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    if args.action == "cache":
        cache_features(args)
    elif args.action == "train":
        train_head(args)
    else:
        train_adapter(args)


if __name__ == "__main__":
    main()
