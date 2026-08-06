"""Run the frozen CUT3R transplant assertions before any pilot training."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

from stereoanyvideo.models.core.cut3r_features import (
    CUT3RFeatureExtractor,
    attachment_valid_mask,
    cut3r_geometry,
    runtime_versions,
    spatially_match_vda,
    widened_attachment,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image_dir",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/"
            "scared_processed/dataset_1/keyframe_1/data/left_rectified"
        ),
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/CUT3R"
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/"
            "weights/cut3r/cut3r_512_dpt_4_64.pth"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "refine-logs/cut3r-replacement-20260728/"
            "prelaunch-audit.json"
        ),
    )
    return parser.parse_args()


def tensor_sha256(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def read_real_frames(image_dir: Path, count: int = 5) -> torch.Tensor:
    paths = sorted(image_dir.glob("*.png"))[:count]
    if len(paths) != count:
        raise RuntimeError(f"Expected {count} images in {image_dir}")
    frames = []
    for path in paths:
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        top = (height - 192) // 2
        left = (width - 320) // 2
        crop = image[top : top + 192, left : left + 320]
        frames.append(torch.from_numpy(crop).permute(2, 0, 1))
    return torch.stack(frames)


def normalize_uint8(images: torch.Tensor, device: torch.device) -> torch.Tensor:
    images = images.float().to(device)[None]
    mean = images.new_tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
    std = images.new_tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
    return (images / 255 - mean) / std


def spatial_audit() -> dict[str, float | int]:
    height, width = 192, 320
    geometry = cut3r_geometry(height, width)
    y, x = torch.meshgrid(
        torch.arange(height, dtype=torch.float64),
        torch.arange(width, dtype=torch.float64),
        indexing="ij",
    )
    ramps = torch.stack((x, y)).unsqueeze(0)
    mapped, valid = spatially_match_vda(ramps, geometry)
    error = (mapped - ramps).abs()[valid.expand_as(mapped)]
    feature_valid = attachment_valid_mask(valid)
    if float(error.max()) >= 1e-8:
        raise RuntimeError(f"Coordinate ramp error is {float(error.max())}")
    return {
        "coordinate_max_abs": float(error.max()),
        "canvas_valid_fraction": float(valid.float().mean()),
        "attachment_valid_fraction": float(feature_valid.float().mean()),
        "resized_height": geometry.resized_height,
        "resized_width": geometry.resized_width,
        "crop_height": geometry.crop_height,
        "crop_width": geometry.crop_width,
    }


def widened_audit() -> dict[str, object]:
    torch.manual_seed(0)
    native = torch.nn.Conv2d(32, 32, kernel_size=4, stride=4).double()
    widened = [widened_attachment(native).double() for _ in range(3)]
    features = torch.randn(2, 32, 32, 48, dtype=torch.float64)
    expected = native(features)
    actual = widened[0](features.repeat(1, 4, 1, 1))
    max_abs = float((expected - actual).abs().max())
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    hashes = [tensor_sha256(module) for module in widened]
    if len(set(hashes)) != 1:
        raise RuntimeError("Widened attachment hashes differ")
    parameter_pointers = [
        (module.weight.data_ptr(), module.bias.data_ptr())
        for module in widened
    ]
    if len(set(parameter_pointers)) != 3:
        raise RuntimeError("Widened attachment storage is shared")
    optimizers = [torch.optim.AdamW(module.parameters()) for module in widened]
    if any(optimizer.state for optimizer in optimizers):
        raise RuntimeError("A fresh widened optimizer has nonempty state")
    return {
        "cpu_fp64_max_abs": max_abs,
        "attachment_sha256": hashes[0],
        "independent_parameter_storage": True,
        "independent_empty_optimizers": True,
    }


def preprocessing_audit(
    extractor: CUT3RFeatureExtractor,
    base_uint8: torch.Tensor,
    device: torch.device,
) -> dict[str, object]:
    from dust3r.utils.image import load_images

    shapes = [
        (192, 320),
        (193, 321),
        (191, 319),
        (256, 320),
        (255, 319),
        (320, 192),
        (321, 193),
        (319, 191),
    ]
    maximum = 0.0
    total = 0.0
    elements = 0
    records = []
    source = base_uint8[0].permute(1, 2, 0).numpy()
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        for index, (height, width) in enumerate(shapes):
            resized = cv2.resize(source, (width, height), interpolation=cv2.INTER_AREA)
            buffer = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0)
            normalized = normalize_uint8(buffer, device)
            wrapper_views, geometry = extractor._preprocess(normalized)

            path = directory / f"{index:02d}.png"
            cv2.imwrite(
                str(path),
                cv2.cvtColor(resized, cv2.COLOR_RGB2BGR),
            )
            reference = load_images(
                [str(path)],
                size=512,
                square_ok=False,
                verbose=False,
            )[0]["img"]
            difference = (wrapper_views[0]["img"].cpu() - reference).abs()
            maximum = max(maximum, float(difference.max()))
            total += float(difference.sum())
            elements += difference.numel()
            records.append(
                {
                    "input_shape": [height, width],
                    "crop_box": [
                        geometry.x0,
                        geometry.y0,
                        geometry.x1,
                        geometry.y1,
                    ],
                    "max_abs": float(difference.max()),
                }
            )
    mean = total / elements
    if maximum != 0 or mean != 0:
        raise RuntimeError(
            f"Official preprocessing mismatch: max={maximum}, mean={mean}"
        )
    return {"max_abs": maximum, "mean_abs": mean, "cases": records}


def compare_results(first, second) -> float:
    maximum = 0.0
    for first_frame, second_frame in zip(first.ress, second.ress):
        if first_frame.keys() != second_frame.keys():
            raise RuntimeError("CUT3R output keys changed under the hook")
        for key in first_frame:
            first_value = first_frame[key]
            second_value = second_frame[key]
            if isinstance(first_value, torch.Tensor):
                maximum = max(
                    maximum,
                    float((first_value - second_value).abs().max()),
                )
    return maximum


@torch.no_grad()
def model_audit(
    extractor: CUT3RFeatureExtractor,
    normalized: torch.Tensor,
) -> dict[str, object]:
    stateful = extractor(normalized)
    extractor.set_state_mode("reset_history")
    reset = extractor(normalized)
    if not torch.equal(stateful[:, 0], reset[:, 0]):
        raise RuntimeError("Stateful/reset first-frame features differ")
    later_difference = float((stateful[:, 1:] - reset[:, 1:]).abs().mean())
    if later_difference == 0:
        raise RuntimeError("Reset-history has no later-frame intervention effect")

    extractor.set_state_mode("stateful")
    repeat = extractor(normalized)
    if not torch.equal(stateful, repeat):
        raise RuntimeError("Independent stateful calls leaked state")

    reverse = normalized.flip(1)
    reverse_first = extractor(reverse)
    stateful_after_reverse = extractor(normalized)
    if not torch.equal(stateful, stateful_after_reverse):
        raise RuntimeError("Call order changed stateful features")
    if reverse_first.shape != stateful.shape:
        raise RuntimeError("Reverse-order feature shape mismatch")

    views, _ = extractor._preprocess(normalized[:, :2])
    extractor._captured = []
    with_hook = extractor.model(views)
    hook_features = [feature.clone() for feature in extractor._captured]
    extractor._hook_handle.remove()
    extractor._captured = []
    without_hook = extractor.model(views)
    extractor._register_hook()
    hook_max_abs = compare_results(with_hook, without_hook)
    if hook_max_abs != 0:
        raise RuntimeError(f"Observation hook changed output by {hook_max_abs}")
    if len(hook_features) != 2:
        raise RuntimeError("Observation hook did not capture both frames")

    if tuple(extractor.parameters()) or extractor.state_dict():
        raise RuntimeError("External CUT3R weights entered wrapper registration")
    return {
        "stateful_shape": list(stateful.shape),
        "first_frame_bit_identical": True,
        "later_state_intervention_mean_abs": later_difference,
        "independent_call_bit_identical": True,
        "call_order_isolated": True,
        "hook_output_max_abs": hook_max_abs,
        "external_registered_parameter_count": 0,
        "external_wrapper_state_keys": [],
    }


def main() -> None:
    args = parse_args()
    device = torch.device("cuda")
    real_uint8 = read_real_frames(args.image_dir)
    normalized = normalize_uint8(real_uint8, device)
    extractor = CUT3RFeatureExtractor(
        source_root=args.source,
        checkpoint=args.checkpoint,
        state_mode="stateful",
        device=device,
    )
    report = {
        "status": "pass",
        "versions": runtime_versions(),
        "spatial": spatial_audit(),
        "widened_attachment": widened_audit(),
        "preprocessing": preprocessing_audit(
            extractor,
            real_uint8,
            device,
        ),
        "model": model_audit(extractor, normalized),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
