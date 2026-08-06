"""Run the official RobIA adaptation recipe on one unlabeled SCARED clip."""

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
    parser.add_argument("--student_checkpoint", type=Path, required=True)
    parser.add_argument("--teacher_checkpoint", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-6)
    return parser.parse_args()


def load_checkpoint(model: torch.nn.Module, path: Path, strict: bool) -> None:
    state = torch.load(path, map_location="cpu")["state_dict"]
    state = {
        key.replace("stereo", "module").replace(
            "feature.embedding", "embedding"
        ): value
        for key, value in state.items()
    }
    model.load_state_dict(state, strict=strict)


def make_sgbm() -> cv2.StereoSGBM:
    return cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=192,
        blockSize=7,
        P1=8 * 3 * 7**2,
        P2=32 * 3 * 7**2,
        uniquenessRatio=5,
        speckleWindowSize=100,
        speckleRange=2,
        disp12MaxDiff=1,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(ROBIA_ROOT / "vendor"))
    sys.path.insert(0, str(ROBIA_ROOT))
    sys.modules.setdefault("wandb", types.ModuleType("wandb"))
    from ruamel.yaml import YAML

    from models.builder import build_model

    config = YAML().load((ROBIA_ROOT / "cfgs/coex.yaml").read_text())
    config["MoE"] = {}

    student_config = config.copy()
    student_config["backbone"]["type"] = "mobilenetv2_100_attex_moe"
    student = torch.nn.DataParallel(
        build_model("robia")(student_config)
    ).cuda()
    load_checkpoint(student, args.student_checkpoint, strict=True)
    student = student.module.eval()

    teacher_config = YAML().load(
        (ROBIA_ROOT / "cfgs/coex.yaml").read_text()
    )
    teacher_config["MoE"] = {}
    teacher_config["backbone"]["type"] = "mobilenetv2_100"
    teacher = torch.nn.DataParallel(
        build_model("coex")(teacher_config)
    ).cuda()
    load_checkpoint(teacher, args.teacher_checkpoint, strict=False)
    teacher = teacher.module.train()

    for parameter in student.parameters():
        parameter.requires_grad = False
    for name, parameter in student.named_parameters():
        if any(key in name for key in ("gate", "emb", "spx")):
            parameter.requires_grad = True

    for parameter in teacher.parameters():
        parameter.requires_grad = False
    for name, parameter in teacher.named_parameters():
        if "bn" in name:
            parameter.requires_grad = True
    for module in teacher.modules():
        if isinstance(module, (torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)):
            module.track_running_stats = False

    optimizer = torch.optim.Adam(
        [
            {
                "params": [p for p in student.parameters() if p.requires_grad],
                "lr": args.lr,
            },
            {
                "params": [p for p in teacher.parameters() if p.requires_grad],
                "lr": args.lr,
            },
        ],
        betas=(0.9, 0.999),
    )

    left_paths = sorted(
        (args.keyframe_dir / "data/left_rectified").glob("*.png")
    )[: args.max_frames]
    right_paths = sorted(
        (args.keyframe_dir / "data/right_rectified").glob("*.png")
    )[: args.max_frames]
    left_frames = []
    right_frames = []
    proxies = []
    sgbm = make_sgbm()
    native_height = native_width = 0
    for left_path, right_path in zip(left_paths, right_paths):
        left_bgr = cv2.imread(str(left_path), cv2.IMREAD_COLOR)
        right_bgr = cv2.imread(str(right_path), cv2.IMREAD_COLOR)
        native_height, native_width = left_bgr.shape[:2]
        input_width = round(
            native_width * args.input_height / native_height
        )
        left_bgr = cv2.resize(
            left_bgr, (input_width, args.input_height)
        )
        right_bgr = cv2.resize(
            right_bgr, (input_width, args.input_height)
        )
        proxy = sgbm.compute(left_bgr, right_bgr).astype(np.float32) / 16.0
        proxy[proxy <= 0] = 0
        proxies.append(torch.from_numpy(proxy)[None])
        left_frames.append(
            torch.from_numpy(
                cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB).copy()
            ).permute(2, 0, 1).float()
            / 255.0
        )
        right_frames.append(
            torch.from_numpy(
                cv2.cvtColor(right_bgr, cv2.COLOR_BGR2RGB).copy()
            ).permute(2, 0, 1).float()
            / 255.0
        )

    left = torch.stack(left_frames)
    right = torch.stack(right_frames)
    proxy = torch.stack(proxies)
    pad = [0, 0, 0, 0]

    for round_index in range(args.rounds):
        for frame_index in range(args.max_frames):
            image_left = left[frame_index : frame_index + 1].cuda()
            image_right = right[frame_index : frame_index + 1].cuda()
            sparse_proxy = proxy[frame_index : frame_index + 1].cuda()
            optimizer.zero_grad()

            teacher_outputs = teacher(
                image_left, image_right, training=True
            )
            teacher_disparity, teacher_outputs, _ = (
                teacher.upsample_disp_to_gt(teacher_outputs, pad)
            )
            dense_proxy = torch.where(
                sparse_proxy == 0, teacher_disparity, sparse_proxy
            )
            valid = (dense_proxy > 0).float()

            student_outputs = student(
                image_left, image_right, training=True
            )
            _, student_outputs, _ = student.upsample_disp_to_gt(
                student_outputs, pad
            )
            data = {"proxy.orig.png": sparse_proxy}
            student_loss, _ = student.compute_loss(
                image_left,
                image_right,
                student_outputs,
                dense_proxy,
                valid,
                adapt_mode="full++",
                proxy_aug_weight=0.1,
                data=data,
            )
            teacher_loss, _ = teacher.compute_loss(
                image_left,
                image_right,
                teacher_outputs,
                dense_proxy,
                valid,
                adapt_mode="full++",
                proxy_aug_weight=0.1,
                data=data,
            )
            student_loss.backward(retain_graph=True)
            teacher_loss.backward()
            optimizer.step()
        print(
            f"round={round_index + 1} "
            f"student_loss={student_loss.item():.6f} "
            f"teacher_loss={teacher_loss.item():.6f}"
        )

    predictions = []
    student.eval()
    with torch.inference_mode():
        for frame_index in range(args.max_frames):
            output = student(
                left[frame_index : frame_index + 1].cuda(),
                right[frame_index : frame_index + 1].cuda(),
                training=False,
            )
            disparity, _, _ = student.upsample_disp_to_gt(output, pad)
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
    print(f"Wrote {len(disparity)} adapted predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
