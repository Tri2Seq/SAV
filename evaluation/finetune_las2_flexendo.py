"""Minimal group-held-out LAS2 adaptation pilot for FlexEndoStereo."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


ALL_GROUPS = (
    "colon_A",
    "colon_B",
    "colon_C",
    "colon_D",
    "stomach_A",
    "stomach_B",
    "stomach_C",
    "stomach_D",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, default=Path("/dev/shm/flexendo"))
    parser.add_argument(
        "--calibration_root",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/"
            "FlexEndoStereo_v1_camera_params"
        ),
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train_groups", nargs="+", choices=ALL_GROUPS, required=True)
    parser.add_argument("--eval_groups", nargs="+", choices=ALL_GROUPS, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--input_height", type=int, default=512)
    parser.add_argument("--input_width", type=int, default=672)
    parser.add_argument("--max_disp", type=int, default=192)
    parser.add_argument("--model_size", choices=("l", "h"), default="l")
    parser.add_argument("--loss_cap", type=float, default=10.0)
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument(
        "--train_scope",
        choices=("refine", "attention", "heads", "recurrent"),
        default="attention",
    )
    return parser.parse_args()


def paired_ids(root: Path, group: str) -> list[str]:
    group_root = root / group
    sets = [
        {path.stem for path in (group_root / folder).glob(f"*{suffix}")}
        for folder, suffix in (
            ("left", ".jpg"),
            ("right", ".jpg"),
            ("disparity", ".npy"),
            ("depth", ".npy"),
            ("mask", ".png"),
        )
    ]
    return sorted(set.intersection(*sets))


class FlexEndoPairs(Dataset):
    def __init__(
        self,
        root: Path,
        groups: list[str],
        height: int,
        width: int,
    ) -> None:
        self.root = root
        self.height = height
        self.width = width
        self.samples = [
            (group, sample_id)
            for group in groups
            for sample_id in paired_ids(root, group)
        ]
        if not self.samples:
            raise RuntimeError(f"No paired samples found for {groups}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        group, sample_id = self.samples[index]
        root = self.root / group
        left = cv2.imread(str(root / "left" / f"{sample_id}.jpg"))
        right = cv2.imread(str(root / "right" / f"{sample_id}.jpg"))
        if left is None or right is None:
            raise IOError(f"Could not read {group}/{sample_id}")
        left = cv2.cvtColor(left, cv2.COLOR_BGR2RGB)
        right = cv2.cvtColor(right, cv2.COLOR_BGR2RGB)
        disparity = np.load(root / "disparity" / f"{sample_id}.npy")
        mask = cv2.imread(
            str(root / "mask" / f"{sample_id}.png"),
            cv2.IMREAD_UNCHANGED,
        )
        native_height, native_width = disparity.shape
        content_width = round(native_width * self.height / native_height)
        if content_width > self.width:
            raise ValueError(
                f"Canvas width {self.width} is smaller than content width "
                f"{content_width}"
            )
        scale_x = content_width / native_width
        left = cv2.resize(left, (content_width, self.height), cv2.INTER_LINEAR)
        right = cv2.resize(right, (content_width, self.height), cv2.INTER_LINEAR)
        disparity = cv2.resize(
            disparity,
            (content_width, self.height),
            interpolation=cv2.INTER_LINEAR,
        ) * scale_x
        mask = cv2.resize(
            mask,
            (content_width, self.height),
            interpolation=cv2.INTER_NEAREST,
        )
        pad_width = self.width - content_width
        left = np.pad(left, ((0, 0), (0, pad_width), (0, 0)))
        right = np.pad(right, ((0, 0), (0, pad_width), (0, 0)))
        disparity = np.pad(disparity, ((0, 0), (0, pad_width)))
        mask = np.pad(mask, ((0, 0), (0, pad_width)))
        valid = (
            (mask > 0)
            & np.isfinite(disparity)
            & (disparity > 0)
            & (disparity < 192)
        )
        return (
            torch.from_numpy(left.copy()).permute(2, 0, 1).float(),
            torch.from_numpy(right.copy()).permute(2, 0, 1).float(),
            torch.from_numpy(disparity.copy()).float(),
            torch.from_numpy(valid),
        )


def set_trainable(model: torch.nn.Module, scope: str) -> int:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if scope == "attention":
        modules = [
            model.fnet.out_conv,
            model.cost_agg.att0,
            model.cost_agg.att2,
            model.cost_agg.att4,
        ]
    elif scope == "recurrent":
        modules = [
            model.cnet,
            model.cam,
            model.sam,
            model.update_block,
            model.stem_2,
            model.spx_2_gru,
            model.spx_gru,
        ]
    else:
        modules = [model.refine_1, model.refine_2, model.refine_3]
        if scope == "heads":
            modules.insert(0, model.cost_agg)
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad_(True)
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


@torch.inference_mode()
def predict_native(
    model: torch.nn.Module,
    left: np.ndarray,
    right: np.ndarray,
    device: torch.device,
    height: int,
    width: int,
    max_disp: int,
) -> np.ndarray:
    native_height, native_width = left.shape[:2]
    content_width = round(native_width * height / native_height)
    if content_width > width:
        raise ValueError(
            f"Canvas width {width} is smaller than content width {content_width}"
        )
    tensors = []
    for image in (left, right):
        image = cv2.resize(image, (content_width, height), cv2.INTER_LINEAR)
        image = np.pad(
            image,
            ((0, 0), (0, width - content_width), (0, 0)),
        )
        tensors.append(
            torch.from_numpy(image.copy())
            .permute(2, 0, 1)
            .float()
            .unsqueeze(0)
            .to(device)
        )
    prediction = model(
        tensors[0],
        tensors[1],
        max_disp=max_disp,
        test_mode=True,
    )
    prediction = F.interpolate(
        prediction[:, :, :, :content_width].float(),
        size=(native_height, native_width),
        mode="bilinear",
        align_corners=False,
    )[0, 0].cpu().numpy()
    return prediction * (native_width / content_width)


@torch.inference_mode()
def fit_affine(
    model: torch.nn.Module,
    data_root: Path,
    groups: list[str],
    device: torch.device,
    height: int,
    width: int,
    max_disp: int,
) -> tuple[float, float]:
    count = 0
    sum_x = sum_y = sum_xx = sum_xy = 0.0
    model.eval()
    for group in groups:
        for sample_id in paired_ids(data_root, group):
            root = data_root / group
            left = cv2.cvtColor(
                cv2.imread(str(root / "left" / f"{sample_id}.jpg")),
                cv2.COLOR_BGR2RGB,
            )
            right = cv2.cvtColor(
                cv2.imread(str(root / "right" / f"{sample_id}.jpg")),
                cv2.COLOR_BGR2RGB,
            )
            target = np.load(root / "disparity" / f"{sample_id}.npy")
            mask = cv2.imread(
                str(root / "mask" / f"{sample_id}.png"),
                cv2.IMREAD_UNCHANGED,
            )
            prediction = predict_native(
                model, left, right, device, height, width, max_disp
            )
            valid = (
                (mask > 0)
                & np.isfinite(target)
                & np.isfinite(prediction)
                & (target > 0)
                & (prediction > 0)
            )
            x = prediction[valid].astype(np.float64)
            y = target[valid].astype(np.float64)
            count += x.size
            sum_x += float(x.sum())
            sum_y += float(y.sum())
            sum_xx += float(x @ x)
            sum_xy += float(x @ y)
    denominator = count * sum_xx - sum_x * sum_x
    scale = (count * sum_xy - sum_x * sum_y) / denominator
    offset = (sum_y - scale * sum_x) / count
    return float(scale), float(offset)


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    data_root: Path,
    groups: list[str],
    device: torch.device,
    height: int,
    width: int,
    max_disp: int,
    calibration_root: Path,
    affine: tuple[float, float] = (1.0, 0.0),
) -> dict:
    fx = float(np.load(calibration_root / "K_new_left.npy")[0, 0])
    cx_left = float(np.load(calibration_root / "K_new_left.npy")[0, 2])
    cx_right = float(np.load(calibration_root / "K_new_right.npy")[0, 2])
    baseline = float(np.asarray(np.load(calibration_root / "baseline.npy")).squeeze())
    offset = cx_left - cx_right
    results = {}
    model.eval()

    for group in groups:
        totals = {"pixels": 0, "abs_error": 0.0, "bad1": 0, "bad2": 0}
        depth_error = []
        for sample_id in paired_ids(data_root, group):
            root = data_root / group
            left = cv2.cvtColor(
                cv2.imread(str(root / "left" / f"{sample_id}.jpg")),
                cv2.COLOR_BGR2RGB,
            )
            right = cv2.cvtColor(
                cv2.imread(str(root / "right" / f"{sample_id}.jpg")),
                cv2.COLOR_BGR2RGB,
            )
            target = np.load(root / "disparity" / f"{sample_id}.npy")
            target_depth = np.load(root / "depth" / f"{sample_id}.npy")
            mask = cv2.imread(
                str(root / "mask" / f"{sample_id}.png"),
                cv2.IMREAD_UNCHANGED,
            )
            prediction = predict_native(
                model, left, right, device, height, width, max_disp
            )
            prediction = affine[0] * prediction + affine[1]
            valid = (
                (mask > 0)
                & np.isfinite(target)
                & np.isfinite(prediction)
                & (target > 0)
                & (prediction > offset)
            )
            error = np.abs(prediction[valid] - target[valid])
            totals["pixels"] += int(error.size)
            totals["abs_error"] += float(error.sum())
            totals["bad1"] += int((error > 1.0).sum())
            totals["bad2"] += int((error > 2.0).sum())
            predicted_depth = fx * baseline / (prediction - offset)
            depth_valid = valid & np.isfinite(target_depth) & (target_depth > 0)
            depth_error.append(
                np.abs(predicted_depth[depth_valid] - target_depth[depth_valid])
            )
        pixels = totals["pixels"]
        results[group] = {
            "pairs": len(paired_ids(data_root, group)),
            "epe_px": totals["abs_error"] / pixels,
            "bad1_pct": 100.0 * totals["bad1"] / pixels,
            "bad2_pct": 100.0 * totals["bad2"] / pixels,
            "depth_mae_mm": float(np.concatenate(depth_error).mean()),
        }

    metrics = ("epe_px", "bad1_pct", "bad2_pct", "depth_mae_mm")
    macro = {
        metric: float(np.mean([results[group][metric] for group in groups]))
        for metric in metrics
    }
    return {"macro": macro, "per_group": results}


def main() -> None:
    args = parse_args()
    if not args.eval_only and set(args.train_groups) & set(args.eval_groups):
        raise ValueError("Training and evaluation groups must be disjoint")
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    sys.path.insert(0, str(args.source.resolve()))
    from core.models import build_model, load_model_weights

    device = torch.device(f"cuda:{args.gpu}")
    model = build_model(
        "las2",
        model_size=args.model_size,
        fnet_pretrained=False,
        max_disp=args.max_disp,
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    load_model_weights(model, checkpoint, strict=True)
    model = model.to(device).eval()
    trainable_parameters = set_trainable(model, args.train_scope)

    before = evaluate(
        model,
        args.data_root,
        args.eval_groups,
        device,
        args.input_height,
        args.input_width,
        args.max_disp,
        args.calibration_root,
    )
    if args.eval_only:
        output = {
            "protocol": {
                "modality": "sparse static stereo; no temporal claim",
                "eval_groups": args.eval_groups,
                "input_height": args.input_height,
                "input_width": args.input_width,
                "max_disp": args.max_disp,
                "model": f"released LAS2-{args.model_size.upper()}, zero-shot",
                "model_size": args.model_size,
            },
            "evaluation": before,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2) + "\n")
        print(json.dumps(before["macro"], indent=2), flush=True)
        return
    affine_before_parameters = fit_affine(
        model,
        args.data_root,
        args.train_groups,
        device,
        args.input_height,
        args.input_width,
        args.max_disp,
    )
    affine_before = evaluate(
        model,
        args.data_root,
        args.eval_groups,
        device,
        args.input_height,
        args.input_width,
        args.max_disp,
        args.calibration_root,
        affine_before_parameters,
    )
    dataset = FlexEndoPairs(
        args.data_root,
        args.train_groups,
        args.input_height,
        args.input_width,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        drop_last=True,
        persistent_workers=True,
        generator=torch.Generator().manual_seed(0),
    )
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.lr,
        weight_decay=1e-5,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=args.steps,
        pct_start=0.05,
    )

    iterator = iter(loader)
    model.eval()
    for step in range(1, args.steps + 1):
        try:
            left, right, target, valid = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            left, right, target, valid = next(iterator)
        left = left.to(device, non_blocking=True)
        right = right.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            predictions = model(
                left,
                right,
                max_disp=args.max_disp,
                test_mode=False,
            )
            if args.model_size == "h":
                weights = (1.0, 0.9, 0.81, 0.729)
                losses = [
                    weight
                    * (prediction[:, 0] - target).abs()[valid].mean()
                    for weight, prediction in zip(weights, predictions[:4])
                ]
                loss = sum(losses) / sum(weights)
            else:
                loss_map = F.smooth_l1_loss(
                    predictions[0][:, 0],
                    target,
                    reduction="none",
                    beta=1.0,
                )
                if args.loss_cap > 0:
                    loss_map = loss_map.clamp(max=args.loss_cap)
                loss = loss_map[valid].mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            1.0,
        )
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 50 == 0:
            print(f"step={step} loss={loss.item():.6f}", flush=True)

    after = evaluate(
        model,
        args.data_root,
        args.eval_groups,
        device,
        args.input_height,
        args.input_width,
        args.max_disp,
        args.calibration_root,
    )
    affine_after_parameters = fit_affine(
        model,
        args.data_root,
        args.train_groups,
        device,
        args.input_height,
        args.input_width,
        args.max_disp,
    )
    affine_after = evaluate(
        model,
        args.data_root,
        args.eval_groups,
        device,
        args.input_height,
        args.input_width,
        args.max_disp,
        args.calibration_root,
        affine_after_parameters,
    )
    gains = {
        metric: 100.0
        * (before["macro"][metric] - after["macro"][metric])
        / before["macro"][metric]
        for metric in before["macro"]
    }
    output = {
        "protocol": {
            "modality": "sparse static stereo; no temporal claim",
            "train_groups": args.train_groups,
            "eval_groups": args.eval_groups,
            "steps": args.steps,
            "seed": 0,
            "trainable_parameters": trainable_parameters,
            "train_scope": args.train_scope,
            "model_size": args.model_size,
            "loss_cap": args.loss_cap,
        },
        "before": before,
        "affine_before": {
            "parameters": {
                "scale": affine_before_parameters[0],
                "offset_px": affine_before_parameters[1],
            },
            **affine_before,
        },
        "after": after,
        "affine_after": {
            "parameters": {
                "scale": affine_after_parameters[0],
                "offset_px": affine_after_parameters[1],
            },
            **affine_after,
        },
        "relative_gain_pct": gains,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    torch.save({"model": model.state_dict(), "protocol": output["protocol"]}, args.output.with_suffix(".pth"))
    print(json.dumps(output["relative_gain_pct"], indent=2), flush=True)


if __name__ == "__main__":
    main()
