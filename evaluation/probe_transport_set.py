"""Test whether a constrained radiometric transport improves correspondence.

This is a mechanism pilot for a transport-aware stereo cost, not a model
evaluation.  At pixels with reliable ground-truth disparity, it ranks the true
right-image location against hard epipolar negatives.  The compared costs are:

* raw_log: squared distance between log-RGB patches;
* gain_invariant: log-RGB after removing each patch's per-channel mean;
* affine_transport: residual after the best positive per-channel affine map;
* chromaticity: squared distance after removing RGB intensity;
* gradient: squared distance between normalized log-luminance gradients.

The key question is whether allowing a small, interpretable nuisance transport
makes the true candidate more distinguishable, on both SCARED and SERV-CT.
"""

import argparse
import json
import os
from glob import glob

import cv2
import numpy as np


SCARED_ROOT = "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared_processed"
SERV_ROOT = "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/SERV-ALL"
SCARED_DISP_SCALE = 128.0
SERV_DISP_SCALE = 256.0


def box_mean(x, radius):
    k = 2 * radius + 1
    return cv2.boxFilter(
        x, ddepth=-1, ksize=(k, k), normalize=True,
        borderType=cv2.BORDER_REFLECT101,
    )


def image_features(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    log_rgb = np.log(np.clip(rgb, 1.0 / 255.0, 1.0))
    chroma = rgb / np.clip(rgb.sum(axis=2, keepdims=True), 1e-4, None)
    log_gray = log_rgb.mean(axis=2)
    gx = cv2.Sobel(log_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(log_gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy + 1e-4)
    grad = np.stack((gx / mag, gy / mag), axis=2)
    return {"log_rgb": log_rgb, "chroma": chroma, "grad": grad}


def remap_feature(feature, map_x, map_y):
    return cv2.remap(
        feature, map_x, map_y, interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )


def candidate_costs(left, right_warped, radius):
    ll, rr = left["log_rgb"], right_warped["log_rgb"]
    raw_log = box_mean((ll - rr) ** 2, radius).mean(axis=2)

    ml, mr = box_mean(ll, radius), box_mean(rr, radius)
    lc, rc = ll - ml, rr - mr
    gain_invariant = box_mean((lc - rc) ** 2, radius).mean(axis=2)

    vl = np.maximum(box_mean(ll * ll, radius) - ml * ml, 1e-5)
    vr = np.maximum(box_mean(rr * rr, radius) - mr * mr, 1e-5)
    cov = box_mean(ll * rr, radius) - ml * mr
    # A negative gain is not a plausible camera/light transport.  When the
    # covariance is negative, fall back to predicting the right patch mean.
    explained = np.maximum(cov, 0.0) ** 2 / vl
    residual = np.maximum(vr - explained, 0.0)
    affine_transport = (residual / vr).mean(axis=2)

    chromaticity = box_mean(
        (left["chroma"] - right_warped["chroma"]) ** 2, radius
    ).mean(axis=2)
    gradient = box_mean(
        (left["grad"] - right_warped["grad"]) ** 2, radius
    ).mean(axis=2)
    return {
        "raw_log": raw_log,
        "gain_invariant": gain_invariant,
        "affine_transport": affine_transport,
        "chromaticity": chromaticity,
        "gradient": gradient,
    }


def load_scared(max_frames):
    count = 0
    for dataset_id in (8, 9):
        pattern = os.path.join(
            SCARED_ROOT, f"dataset_{dataset_id}", "keyframe_*"
        )
        for keyframe in sorted(glob(pattern)):
            left = sorted(glob(os.path.join(keyframe, "data/left_rectified/*.png")))
            right = sorted(glob(os.path.join(keyframe, "data/right_rectified/*.png")))
            disp = sorted(glob(os.path.join(keyframe, "data/disparity/*.png")))
            # Only use frames closest to the keyframe, where warped SCARED GT is
            # empirically most trustworthy.
            for index in range(min(2, len(left), len(right), len(disp))):
                image_l = cv2.imread(left[index])
                image_r = cv2.imread(right[index])
                raw_disp = cv2.imread(disp[index], cv2.IMREAD_UNCHANGED)
                if image_l is None or image_r is None or raw_disp is None:
                    continue
                disparity = raw_disp.astype(np.float32) / SCARED_DISP_SCALE
                yield "scared", image_l, image_r, disparity, disparity > 0
                count += 1
                if count >= max_frames:
                    return


def load_serv(max_frames):
    count = 0
    for experiment in ("Experiment_1", "Experiment_2"):
        pattern = os.path.join(SERV_ROOT, experiment, "Left_rectified/*.png")
        for left_path in sorted(glob(pattern)):
            index = os.path.splitext(os.path.basename(left_path))[0]
            right_path = os.path.join(
                SERV_ROOT, experiment, "Right_rectified", f"{index}.png"
            )
            disp_path = os.path.join(
                SERV_ROOT, experiment, "Ground_truth_CT/Disparity", f"{index}.png"
            )
            occ_path = os.path.join(
                SERV_ROOT, experiment, "Ground_truth_CT/OcclusionL", f"{index}.png"
            )
            image_l = cv2.imread(left_path)
            image_r = cv2.imread(right_path)
            raw_disp = cv2.imread(disp_path, cv2.IMREAD_UNCHANGED)
            if image_l is None or image_r is None or raw_disp is None:
                continue
            disparity = raw_disp.astype(np.float32) / SERV_DISP_SCALE
            valid = disparity > 0
            occlusion = cv2.imread(occ_path)
            if occlusion is not None:
                valid &= occlusion.max(axis=2) < 40
            yield "servct", image_l, image_r, disparity, valid
            count += 1
            if count >= max_frames:
                return


def evaluate_pair(image_l, image_r, disparity, valid, args, rng):
    height, width = disparity.shape
    margin = max(abs(v) for v in args.offsets) + args.patch_radius + 2
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )
    true_x = xx - disparity
    valid = valid.copy()
    valid[:margin] = False
    valid[-margin:] = False
    valid[:, :margin] = False
    valid[:, -margin:] = False
    valid &= true_x >= margin
    valid &= true_x < width - margin

    ys, xs = np.nonzero(valid)
    if ys.size > args.points_per_frame:
        chosen = rng.choice(ys.size, args.points_per_frame, replace=False)
        ys, xs = ys[chosen], xs[chosen]
    if ys.size < 100:
        return None

    left = image_features(image_l)
    right = image_features(image_r)
    all_costs = {}
    for offset in args.offsets:
        map_x = (true_x - offset).astype(np.float32)
        warped = {
            name: remap_feature(feature, map_x, yy)
            for name, feature in right.items()
        }
        costs = candidate_costs(left, warped, args.patch_radius)
        for name, cost in costs.items():
            all_costs.setdefault(name, []).append(cost[ys, xs])

    correct_index = args.offsets.index(0)
    result = {}
    for name, cost_list in all_costs.items():
        cost = np.stack(cost_list, axis=1)
        correct = cost[:, correct_index]
        negatives = np.delete(cost, correct_index, axis=1)
        pairwise_auc = float((correct[:, None] < negatives).mean())
        top1 = float((cost.argmin(axis=1) == correct_index).mean())
        margin_value = float((negatives.min(axis=1) - correct).mean())
        result[name] = {
            "n": int(cost.shape[0]),
            "pairwise_auc": pairwise_auc,
            "top1": top1,
            "margin": margin_value,
        }
    return result


def aggregate(per_frame):
    names = sorted(per_frame[0])
    output = {}
    for name in names:
        total = sum(frame[name]["n"] for frame in per_frame)
        output[name] = {"n": total}
        output[name].update({
            metric: sum(
                frame[name][metric] * frame[name]["n"] for frame in per_frame
            ) / total
            for metric in ("pairwise_auc", "top1", "margin")
        })
    return output


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--offsets", type=int, nargs="+",
        default=[-8, -4, -2, -1, 0, 1, 2, 4, 8],
    )
    parser.add_argument("--patch_radius", type=int, default=3)
    parser.add_argument("--points_per_frame", type=int, default=20000)
    parser.add_argument("--max_frames", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="results/transport_set_pilot.json")
    return parser.parse_args()


def main():
    args = parse_args()
    if 0 not in args.offsets:
        raise ValueError("--offsets must include 0")
    rng = np.random.default_rng(args.seed)
    by_dataset = {"scared": [], "servct": []}
    loaders = (load_scared(args.max_frames), load_serv(args.max_frames))
    for loader in loaders:
        for dataset, image_l, image_r, disparity, valid in loader:
            result = evaluate_pair(
                image_l, image_r, disparity, valid, args, rng
            )
            if result is not None:
                by_dataset[dataset].append(result)
                print(f"{dataset}: processed {len(by_dataset[dataset])} frames")

    summary = {
        dataset: aggregate(frames)
        for dataset, frames in by_dataset.items() if frames
    }
    output = {
        "config": vars(args),
        "summary": summary,
        "frames": {name: len(value) for name, value in by_dataset.items()},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(output, handle, indent=2)

    print("\nPairwise AUC / top-1 correct-candidate rate")
    for dataset, metrics in summary.items():
        print(f"\n{dataset}")
        for name, values in metrics.items():
            print(
                f"  {name:20s} AUC {values['pairwise_auc']:.4f}  "
                f"top1 {values['top1']:.4f}  margin {values['margin']:+.6f}"
            )
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
