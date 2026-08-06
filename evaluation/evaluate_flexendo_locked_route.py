"""Locked static-stereo evaluation of the SCARED-selected expert route."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr


SEQUENCES = (
    "colon_A",
    "colon_B",
    "colon_C",
    "colon_D",
    "stomach_A",
    "stomach_B",
    "stomach_C",
    "stomach_D",
)
ROUTE_THRESHOLD_RHO = 0.15


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_root",
        type=Path,
        default=Path("/tmp/flexendo_locked_gt"),
    )
    parser.add_argument(
        "--image_cache",
        type=Path,
        default=Path("/tmp/flexendo_data/test"),
    )
    parser.add_argument(
        "--promoted_checkpoint",
        type=Path,
        default=Path(
            "checkpoints/local/promoted.pth"
        ),
    )
    parser.add_argument(
        "--expert_checkpoint",
        type=Path,
        default=Path(
            "checkpoints/local/expert_seed0.pth"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/auto_review_round1/flexendo_locked_route.json"),
    )
    parser.add_argument(
        "--prediction_cache",
        type=Path,
        default=Path("/tmp/flexendo_locked_predictions/promoted"),
    )
    parser.add_argument("--gpu", type=int, default=1)
    return parser.parse_args()


def paired_ids(sequence_root: Path) -> list[str]:
    sets = []
    for folder, suffix in (("disparity", ".npy"), ("mask", ".png")):
        sets.append({path.stem for path in (sequence_root / folder).glob(f"*{suffix}")})
    ids = sorted(set.intersection(*sets))
    if not ids or any(len(items) != len(ids) for items in sets):
        raise RuntimeError(
            f"{sequence_root.name}: unpaired files "
            f"{[len(items) for items in sets]}, intersection={len(ids)}"
        )
    return ids


def load_cached_sequence(
    image_cache: Path,
    sequence: str,
    expected_pairs: int,
) -> list[torch.Tensor]:
    index = json.loads((image_cache / "index.json").read_text())
    sample = torch.load(
        image_cache / index[sequence],
        map_location="cpu",
        weights_only=False,
    )[0]
    images = sample["images"]
    if sample["key"] != sequence or len(images) != 2 * expected_pairs:
        raise RuntimeError(
            f"{sequence}: cache key={sample['key']}, "
            f"images={len(images)}, expected={2 * expected_pairs}"
        )
    return images


def decode_pair(
    encoded_images: list[torch.Tensor],
    index: int,
) -> tuple[np.ndarray, np.ndarray]:
    images = []
    for encoded in encoded_images[2 * index : 2 * index + 2]:
        image = cv2.imdecode(encoded.numpy(), cv2.IMREAD_COLOR)
        if image is None:
            raise IOError(f"Could not decode cached pair {index}")
        images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return images[0], images[1]


def predict_pairs(
    model,
    left_images: list[np.ndarray],
    right_images: list[np.ndarray],
    height: int,
    iters: int,
) -> list[np.ndarray]:
    from stereoanyvideo.models.core.utils.utils import InputPadder

    batch_size = len(left_images)
    native_height, native_width = left_images[0].shape[:2]
    input_width = round(native_width * height / native_height)
    pair = torch.from_numpy(
        np.stack(
            [
                np.stack([left, right])
                for left, right in zip(left_images, right_images)
            ]
        ).transpose(0, 1, 4, 2, 3).copy()
    ).float()
    pair = F.interpolate(
        pair.flatten(0, 1),
        size=(height, input_width),
        mode="bilinear",
        align_corners=False,
    ).unflatten(0, (batch_size, 2))
    # T=1 collapses the model's 3D update to near-zero disparity. Repeating the
    # same pair twice is the shortest valid static input and adds no other view.
    left_tensor = pair[:, 0, None].repeat(1, 2, 1, 1, 1)
    right_tensor = pair[:, 1, None].repeat(1, 2, 1, 1, 1)
    padder = InputPadder(left_tensor.flatten(0, 1).shape, divis_by=32)
    left_tensor, right_tensor = padder.pad(
        left_tensor.flatten(0, 1),
        right_tensor.flatten(0, 1),
    )
    left_tensor = left_tensor.unflatten(0, (batch_size, 2))
    right_tensor = right_tensor.unflatten(0, (batch_size, 2))
    with torch.inference_mode():
        prediction = model.model(
            left_tensor.cuda(),
            right_tensor.cuda(),
            iters=iters,
            test_mode=True,
        )
    disparity = (
        padder.unpad(prediction[1, :, :1]).abs().float().cpu()
    )
    disparity = F.interpolate(
        disparity,
        size=(native_height, native_width),
        mode="bilinear",
        align_corners=False,
    )
    disparity *= native_width / input_width
    return [item[0].numpy() for item in disparity]


def frame_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float | int]:
    valid = (
        (mask > 0)
        & (target > 0)
        & np.isfinite(target)
        & np.isfinite(prediction)
        & (prediction > 0)
    )
    error = np.abs(prediction[valid] - target[valid])
    return {
        "epe_px": float(error.mean()),
        "bad1_pct": float((error > 1.0).mean() * 100.0),
        "bad2_pct": float((error > 2.0).mean() * 100.0),
        "valid_pixels": int(error.size),
        "pred_p95_px": float(
            np.percentile(prediction[np.isfinite(prediction)], 95)
        ),
        "gt_p95_px": float(np.percentile(target[valid], 95)),
    }


@torch.inference_mode()
def zncc_w5_costs(
    encoded_images: list[torch.Tensor],
    promoted: np.ndarray,
    expert: np.ndarray,
) -> dict[str, float]:
    from stereoanyvideo.evaluation.evaluate_fast_bida_selector import (
        candidate_costs,
        census_features,
        grayscale,
    )

    frame_costs = {"promoted": [], "expert": []}
    for index, (promoted_disp, expert_disp) in enumerate(zip(promoted, expert)):
        left, right = decode_pair(encoded_images, index)
        tensors = []
        for image in (left, right):
            tensors.append(
                torch.from_numpy(np.ascontiguousarray(image))
                .permute(2, 0, 1)
                .cuda()
                .float()
                / 255.0
            )
        left_gray, right_gray = (grayscale(image) for image in tensors)
        left_census, indices = census_features(left_gray)
        right_census, _ = census_features(right_gray)
        outputs = {}
        for branch, disparity in (
            ("promoted", promoted_disp),
            ("expert", expert_disp),
        ):
            outputs[branch] = candidate_costs(
                left_gray,
                right_gray,
                left_census,
                right_census,
                indices,
                torch.from_numpy(disparity).cuda(),
            )
        promoted_costs, promoted_masks = outputs["promoted"]
        expert_costs, expert_masks = outputs["expert"]
        common = (
            promoted_masks["zncc"][5]
            & expert_masks["zncc"][5]
        )
        frame_costs["promoted"].append(
            float(promoted_costs["zncc"][5][common].median())
        )
        frame_costs["expert"].append(
            float(expert_costs["zncc"][5][common].median())
        )
    return {
        branch: float(np.median(values))
        for branch, values in frame_costs.items()
    }


def aggregate_frames(
    rows: list[dict[str, float | int]],
    clip_pred_p95_px: float,
    image_width: int,
) -> dict[str, float | int]:
    total = sum(int(row["valid_pixels"]) for row in rows)
    return {
        key: float(
            sum(float(row[key]) * int(row["valid_pixels"]) for row in rows)
            / total
        )
        for key in ("epe_px", "bad1_pct", "bad2_pct")
    } | {
        "frames": len(rows),
        "valid_pixels": total,
        "mean_frame_pred_p95_px": float(
            np.mean([float(row["pred_p95_px"]) for row in rows])
        ),
        "clip_pred_p95_px": clip_pred_p95_px,
        "clip_pred_rho95": clip_pred_p95_px / image_width,
        "mean_frame_gt_p95_px": float(
            np.mean([float(row["gt_p95_px"]) for row in rows])
        ),
    }


def evaluate_checkpoint(
    data_root: Path,
    image_cache: Path,
    checkpoint: Path,
    height: int,
    iters: int,
    prediction_cache: Path | None = None,
    selector_promoted_cache: Path | None = None,
) -> dict[str, dict]:
    from stereoanyvideo.models.stereoanyvideo_model import StereoAnyVideoModel

    print(f"Loading {checkpoint} (height={height}, iters={iters})", flush=True)
    model = StereoAnyVideoModel(model_weights=str(checkpoint)).eval()
    results = {}
    for sequence in SEQUENCES:
        sequence_root = data_root / sequence
        rows = []
        prediction_pixels = []
        prediction_arrays = []
        start = time.time()
        ids = paired_ids(sequence_root)
        encoded_images = load_cached_sequence(
            image_cache, sequence, expected_pairs=len(ids)
        )
        for start_index in range(0, len(ids), 4):
            batch_ids = ids[start_index : start_index + 4]
            pairs = [
                decode_pair(encoded_images, index)
                for index in range(
                    start_index,
                    min(start_index + 4, len(ids)),
                )
            ]
            predictions = predict_pairs(
                model,
                [pair[0] for pair in pairs],
                [pair[1] for pair in pairs],
                height,
                iters,
            )
            for frame_id, prediction in zip(batch_ids, predictions):
                prediction_pixels.append(prediction.reshape(-1))
                prediction_arrays.append(prediction)
                target = np.load(
                    sequence_root / "disparity" / f"{frame_id}.npy"
                ).astype(np.float32)
                mask = cv2.imread(
                    str(sequence_root / "mask" / f"{frame_id}.png"),
                    cv2.IMREAD_UNCHANGED,
                )
                row = {"frame_id": frame_id}
                row.update(frame_metrics(prediction, target, mask))
                rows.append(row)
        results[sequence] = {
            **aggregate_frames(
                rows,
                float(np.percentile(np.concatenate(prediction_pixels), 95)),
                pairs[0][0].shape[1],
            ),
            "per_frame": rows,
            "seconds": time.time() - start,
        }
        stacked_predictions = np.stack(prediction_arrays)
        if prediction_cache is not None:
            prediction_cache.mkdir(parents=True, exist_ok=True)
            np.save(prediction_cache / f"{sequence}.npy", stacked_predictions)
        if selector_promoted_cache is not None:
            results[sequence]["zncc_w5_costs"] = zncc_w5_costs(
                encoded_images,
                np.load(selector_promoted_cache / f"{sequence}.npy"),
                stacked_predictions,
            )
        print(
            f"{sequence}: EPE={results[sequence]['epe_px']:.4f}, "
            f"p95={results[sequence]['clip_pred_p95_px']:.2f}",
            flush=True,
        )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def macro(rows: dict[str, dict]) -> dict[str, float]:
    return {
        key: float(np.mean([float(rows[name][key]) for name in SEQUENCES]))
        for key in ("epe_px", "bad1_pct", "bad2_pct")
    }


def main() -> None:
    args = parse_args()
    torch.cuda.set_device(args.gpu)
    torch.set_num_threads(4)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    manifest = {name: paired_ids(args.data_root / name) for name in SEQUENCES}
    print(
        "Predeclared manifest: "
        + ", ".join(f"{name}={len(ids)}" for name, ids in manifest.items()),
        flush=True,
    )
    promoted = evaluate_checkpoint(
        args.data_root,
        args.image_cache,
        args.promoted_checkpoint,
        height=512,
        iters=20,
        prediction_cache=args.prediction_cache,
    )
    expert = evaluate_checkpoint(
        args.data_root,
        args.image_cache,
        args.expert_checkpoint,
        height=224,
        iters=2,
        selector_promoted_cache=args.prediction_cache,
    )

    routed = {}
    benefit = []
    p95 = []
    for name in SEQUENCES:
        use_expert = promoted[name]["clip_pred_rho95"] > ROUTE_THRESHOLD_RHO
        source = expert if use_expert else promoted
        routed[name] = {
            **{
                key: source[name][key]
                for key in (
                    "epe_px",
                    "bad1_pct",
                    "bad2_pct",
                    "frames",
                    "valid_pixels",
                )
            },
            "selected_branch": "expert" if use_expert else "promoted",
            "promoted_pred_p95_px": promoted[name]["clip_pred_p95_px"],
            "promoted_pred_rho95": promoted[name]["clip_pred_rho95"],
            "expert_epe_benefit_px": (
                promoted[name]["epe_px"] - expert[name]["epe_px"]
            ),
        }
        p95.append(float(promoted[name]["clip_pred_p95_px"]))
        benefit.append(float(routed[name]["expert_epe_benefit_px"]))

    output = {
        "protocol": {
            "status": "strictly_locked_external_static_stereo_evaluation",
            "dataset": "FlexEndoStereo_v1",
            "dataset_ownership": "laboratory-private local dataset",
            "predeclared_sequences": list(SEQUENCES),
            "all_available_paired_frames": {
                name: len(ids) for name, ids in manifest.items()
            },
            "image_cache": str(args.image_cache),
            "total_pairs": sum(len(ids) for ids in manifest.values()),
            "inference_unit": "one independent stereo pair repeated to T=2; "
            "no cross-pair temporal context",
            "promoted": {
                "checkpoint": str(args.promoted_checkpoint),
                "input_height": 512,
                "iterations": 20,
            },
            "expert": {
                "checkpoint": str(args.expert_checkpoint),
                "input_height": 224,
                "iterations": 2,
            },
            "route": {
                "statistic": "per-sequence Q95(predicted disparity) divided "
                "by native image width",
                "threshold_rho95": ROUTE_THRESHOLD_RHO,
                "source": "SCARED 192px / 1280px = 0.15, predeclared "
                "before reading FlexEndo metrics",
                "uses_gt": False,
            },
            "temporal_components": "not run; dataset is sparse static stereo",
            "lightglue": "not run in the primary locked static evaluation",
            "gt_provenance": (
                "Real depth-camera point clouds transformed into the left "
                "endoscope frame, densified by Poisson reconstruction, and "
                "rendered to depth/disparity. Not NeRF pseudo-GT, but subject "
                "to calibration, registration, reconstruction, and "
                "interpolation error."
            ),
        },
        "macro": {
            "promoted_raw": macro(promoted),
            "expert_raw": macro(expert),
            "frozen_routed_raw": macro(routed),
        },
        "routing_analysis": {
            "expert_routes": sum(
                row["selected_branch"] == "expert" for row in routed.values()
            ),
            "expert_benefit_sequences": sum(value > 0 for value in benefit),
            "pearson_p95_vs_expert_benefit": float(pearsonr(p95, benefit).statistic),
            "spearman_p95_vs_expert_benefit": float(
                spearmanr(p95, benefit).statistic
            ),
            "per_sequence": routed,
        },
        "per_sequence": {
            "promoted_raw": promoted,
            "expert_raw": expert,
            "frozen_routed_raw": routed,
        },
    }
    zncc_routed = {}
    for name in SEQUENCES:
        costs = expert[name]["zncc_w5_costs"]
        use_expert = costs["expert"] < costs["promoted"]
        source = expert if use_expert else promoted
        zncc_routed[name] = {
            **{
                key: source[name][key]
                for key in (
                    "epe_px",
                    "bad1_pct",
                    "bad2_pct",
                    "frames",
                    "valid_pixels",
                )
            },
            "selected_branch": "expert" if use_expert else "promoted",
            "promoted_cost": costs["promoted"],
            "expert_cost": costs["expert"],
            "expert_epe_benefit_px": (
                promoted[name]["epe_px"] - expert[name]["epe_px"]
            ),
        }
    output["macro"]["frozen_zncc_w5_routed_raw"] = macro(zncc_routed)
    output["selector_analysis"] = {
        "selector": "ZNCC window 5",
        "uses_gt": False,
        "aggregation": "common-visible pixel median per pair, then sequence median",
        "expert_routes": sum(
            row["selected_branch"] == "expert"
            for row in zncc_routed.values()
        ),
        "expert_sequences": [
            name
            for name, row in zncc_routed.items()
            if row["selected_branch"] == "expert"
        ],
        "routing_accuracy": float(
            np.mean(
                [
                    (row["selected_branch"] == "expert")
                    == (row["expert_epe_benefit_px"] > 0)
                    for row in zncc_routed.values()
                ]
            )
        ),
        "per_sequence": zncc_routed,
    }
    output["per_sequence"]["frozen_zncc_w5_routed_raw"] = zncc_routed
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output["macro"], indent=2), flush=True)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
