"""Probe whether video makes cross-view appearance transport identifiable.

For a left-image material track, GT disparity gives an oracle right candidate
path.  Fixed epipolar offsets create hard negative paths.  The probe compares:

* single: frozen-feature matching in the final frame;
* mean/median: generic temporal aggregation;
* transport: a material-track feature transport estimated from earlier frames,
  then used to predict the final cross-view feature residual;
* consensus: median matching cost plus transport stability.

Dense optical flow is used only to follow the left material point.  GT disparity
is deliberately used for all right paths: this is a mechanism viability test,
not an end-to-end evaluation.  Any surviving method must later replace the
oracle path with predicted geometry.
"""

import argparse
import json
import os
from glob import glob

import cv2
import numpy as np
import torch
import torch.nn.functional as F


SCARED_ROOT = "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared_processed"
SERV_ROOT = "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/SERV-ALL"


def load_fnet(checkpoint, device):
    from stereoanyvideo.models.core.extractor import BasicEncoder

    encoder = BasicEncoder(
        output_dim=96, norm_fn="instance", dropout=0
    ).to(device)
    checkpoint_data = torch.load(
        checkpoint, map_location="cpu", weights_only=False
    )
    state = checkpoint_data.get("model", checkpoint_data)
    prefix = "fnet."
    encoder.load_state_dict({
        key[len(prefix):]: value
        for key, value in state.items() if key.startswith(prefix)
    }, strict=True)
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return encoder


def scared_sequences(dataset_ids, window, max_sequences):
    sequences = []
    for dataset_id in dataset_ids:
        pattern = os.path.join(
            SCARED_ROOT, f"dataset_{dataset_id}", "keyframe_*"
        )
        for keyframe in sorted(glob(pattern)):
            left = sorted(glob(os.path.join(
                keyframe, "data/left_rectified/*.png"
            )))
            right = sorted(glob(os.path.join(
                keyframe, "data/right_rectified/*.png"
            )))
            disparity = sorted(glob(os.path.join(
                keyframe, "data/disparity/*.png"
            )))
            if min(len(left), len(right), len(disparity)) < window:
                continue
            sequences.append({
                "name": f"scared_d{dataset_id}_{os.path.basename(keyframe)}",
                "left": left[:window],
                "right": right[:window],
                "disparity": disparity[:window],
                "disp_scale": 128.0,
                "occlusion": [],
            })
            if 0 < max_sequences <= len(sequences):
                return sequences
    return sequences


def serv_sequences(window):
    sequences = []
    for experiment in ("Experiment_1", "Experiment_2"):
        left = sorted(glob(os.path.join(
            SERV_ROOT, experiment, "Left_rectified/*.png"
        )))
        right = sorted(glob(os.path.join(
            SERV_ROOT, experiment, "Right_rectified/*.png"
        )))
        disparity = sorted(glob(os.path.join(
            SERV_ROOT, experiment, "Ground_truth_CT/Disparity/*.png"
        )))
        occlusion = sorted(glob(os.path.join(
            SERV_ROOT, experiment, "Ground_truth_CT/OcclusionL/*.png"
        )))
        count = min(len(left), len(right), len(disparity))
        for start in range(max(count - window + 1, 0)):
            stop = start + window
            sequences.append({
                "name": f"servct_{experiment}_{start:02d}_{stop:02d}",
                "left": left[start:stop],
                "right": right[start:stop],
                "disparity": disparity[start:stop],
                "disp_scale": 256.0,
                "occlusion": occlusion[start:stop],
            })
    return sequences


def resize_frame(path, width):
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(path)
    if width <= 0 or image.shape[1] == width:
        return image
    height = round(image.shape[0] * width / image.shape[1])
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def resize_disparity(path, width, scale):
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(path)
    disparity = raw.astype(np.float32) / scale
    if width <= 0 or raw.shape[1] == width:
        return disparity
    resize_scale = width / raw.shape[1]
    height = round(raw.shape[0] * resize_scale)
    return cv2.resize(
        disparity, (width, height), interpolation=cv2.INTER_NEAREST
    ) * resize_scale


def resize_valid_mask(path, width, shape):
    if not path:
        return np.ones(shape, dtype=bool)
    image = cv2.imread(path)
    if image is None:
        return np.ones(shape, dtype=bool)
    valid = image.max(axis=2) < 40
    if valid.shape[::-1] != (width, shape[0]):
        valid = cv2.resize(
            valid.astype(np.uint8), (shape[1], shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
    return valid


def compute_tracks(images, initial_xy, cycle_threshold):
    forward = []
    backward = []
    gray = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in images]
    for first, second in zip(gray[:-1], gray[1:]):
        forward.append(cv2.calcOpticalFlowFarneback(
            first, second, None, 0.5, 4, 21, 3, 5, 1.2, 0
        ))
        backward.append(cv2.calcOpticalFlowFarneback(
            second, first, None, 0.5, 4, 21, 3, 5, 1.2, 0
        ))

    tracks = [initial_xy.astype(np.float32)]
    reliable = np.ones(initial_xy.shape[0], dtype=bool)
    for flow_fw, flow_bw in zip(forward, backward):
        previous = tracks[-1]
        sampled_fw = sample_numpy(flow_fw, previous)
        current = previous + sampled_fw
        sampled_bw = sample_numpy(flow_bw, current)
        cycle = np.linalg.norm(sampled_fw + sampled_bw, axis=1)
        height, width = flow_fw.shape[:2]
        reliable &= (
            (cycle < cycle_threshold)
            & (current[:, 0] >= 4) & (current[:, 0] < width - 4)
            & (current[:, 1] >= 4) & (current[:, 1] < height - 4)
        )
        tracks.append(current)
    return np.stack(tracks, axis=0), reliable


def sample_numpy(array, xy):
    chunks = []
    for start in range(0, xy.shape[0], 30000):
        current = xy[start:start + 30000]
        map_x = current[:, 0].astype(np.float32)[:, None]
        map_y = current[:, 1].astype(np.float32)[:, None]
        chunks.append(cv2.remap(
            array, map_x, map_y, interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        ))
    sampled = np.concatenate(chunks, axis=0)
    if array.ndim == 2:
        return sampled[:, 0]
    return sampled[:, 0, :]


def encode_pair(encoder, image_l, image_r, device):
    rgb_l = cv2.cvtColor(image_l, cv2.COLOR_BGR2RGB)
    rgb_r = cv2.cvtColor(image_r, cv2.COLOR_BGR2RGB)
    images = np.stack((rgb_l, rgb_r)).astype(np.float32) / 255.0
    tensor = torch.from_numpy(images).permute(0, 3, 1, 2).to(device)
    mean = tensor.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = tensor.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    with torch.no_grad():
        feature = encoder((tensor - mean) / std).float()
        feature = F.normalize(feature, dim=1)
    return feature[0], feature[1]


def sample_feature(feature, xy, image_shape):
    height, width = image_shape[:2]
    coordinates = torch.from_numpy(xy).to(feature.device)
    grid = torch.stack((
        2.0 * coordinates[:, 0] / max(width - 1, 1) - 1.0,
        2.0 * coordinates[:, 1] / max(height - 1, 1) - 1.0,
    ), dim=-1)[None, :, None]
    sampled = F.grid_sample(
        feature[None], grid, mode="bilinear", padding_mode="zeros",
        align_corners=True,
    )
    return sampled[0, :, :, 0].transpose(0, 1)


def extract_sequence(sequence, encoder, args, rng, device):
    images_l = [resize_frame(path, args.width) for path in sequence["left"]]
    images_r = [resize_frame(path, args.width) for path in sequence["right"]]
    disparities = [
        resize_disparity(path, args.width, sequence["disp_scale"])
        for path in sequence["disparity"]
    ]
    valid_masks = [
        (disparity > 0) & resize_valid_mask(
            sequence["occlusion"][index]
            if sequence["occlusion"] else "",
            disparity.shape[1], disparity.shape,
        )
        for index, disparity in enumerate(disparities)
    ]

    yy, xx = np.nonzero(valid_masks[0])
    margin = max(abs(offset) for offset in args.offsets) + 8
    keep = (
        (xx >= margin) & (xx < disparities[0].shape[1] - margin)
        & (yy >= 8) & (yy < disparities[0].shape[0] - 8)
    )
    xy = np.stack((xx[keep], yy[keep]), axis=-1)
    if xy.shape[0] > args.points_per_sequence * 4:
        chosen = rng.choice(
            xy.shape[0], args.points_per_sequence * 4, replace=False
        )
        xy = xy[chosen]
    tracks, reliable = compute_tracks(
        images_l, xy, args.cycle_threshold
    )

    sampled_disparities = []
    for index, (disparity, valid) in enumerate(
        zip(disparities, valid_masks)
    ):
        sampled = sample_numpy(disparity, tracks[index])
        sampled_valid = sample_numpy(
            valid.astype(np.float32), tracks[index]
        ) > 0.5
        reliable &= sampled_valid & (sampled > 0)
        sampled_disparities.append(sampled)
    tracks = tracks[:, reliable]
    sampled_disparities = np.stack(sampled_disparities, axis=0)[:, reliable]
    if tracks.shape[1] < args.min_points:
        print(
            f"{sequence['name']}: only {tracks.shape[1]} reliable tracks "
            f"after flow/GT filtering"
        )
        return None
    if tracks.shape[1] > args.points_per_sequence:
        chosen = rng.choice(
            tracks.shape[1], args.points_per_sequence, replace=False
        )
        tracks = tracks[:, chosen]
        sampled_disparities = sampled_disparities[:, chosen]

    left_features = []
    right_features = []
    for index, (image_l, image_r) in enumerate(zip(images_l, images_r)):
        feature_l, feature_r = encode_pair(
            encoder, image_l, image_r, device
        )
        left_features.append(
            sample_feature(feature_l, tracks[index], image_l.shape)
        )
        candidates = []
        for offset in args.offsets:
            right_xy = tracks[index].copy()
            right_xy[:, 0] -= sampled_disparities[index] + offset
            candidates.append(
                sample_feature(feature_r, right_xy, image_r.shape)
            )
        right_features.append(torch.stack(candidates, dim=1))

    left = torch.stack(left_features, dim=0)
    right = torch.stack(right_features, dim=0)
    residual = right - left[:, :, None]
    cosine_cost = 1.0 - (right * left[:, :, None]).sum(dim=-1)

    single = cosine_cost[-1]
    mean = cosine_cost.mean(dim=0)
    median = cosine_cost.median(dim=0).values
    past_transport = residual[:-1].median(dim=0).values
    transport_error = (
        residual[-1] - past_transport
    ).square().mean(dim=-1)
    transport_variance = (
        residual - residual.median(dim=0).values[None]
    ).square().mean(dim=(0, 3))

    scores = {
        "single": single,
        "mean": mean,
        "median": median,
    }
    for weight in args.weights:
        label = f"{weight:g}"
        scores[f"predictive_{label}"] = single + weight * transport_error
        scores[f"consensus_{label}"] = median + weight * transport_variance
    return {name: value.detach().cpu().numpy() for name, value in scores.items()}


def empty_counts():
    return {"points": 0, "pairs": 0, "wins": 0, "top1": 0}


def add_counts(counts, costs, correct_index):
    correct = costs[:, correct_index]
    negative = np.delete(costs, correct_index, axis=1)
    counts["points"] += int(costs.shape[0])
    counts["pairs"] += int(negative.size)
    counts["wins"] += int((correct[:, None] < negative).sum())
    counts["top1"] += int((costs.argmin(axis=1) == correct_index).sum())


def summarize(counts):
    return {
        "points": counts["points"],
        "pairwise_auc": counts["wins"] / max(counts["pairs"], 1),
        "top1": counts["top1"] / max(counts["points"], 1),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="./checkpoints/StereoAnyVideo_MIX.pth")
    parser.add_argument("--scared_ids", type=int, nargs="*", default=[])
    parser.add_argument("--servct", action="store_true")
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--max_sequences", type=int, default=0)
    parser.add_argument("--points_per_sequence", type=int, default=4000)
    parser.add_argument("--min_points", type=int, default=300)
    parser.add_argument("--cycle_threshold", type=float, default=1.5)
    parser.add_argument(
        "--offsets", type=float, nargs="+",
        default=[-4, -2, -1, -0.5, 0, 0.5, 1, 2, 4],
    )
    parser.add_argument(
        "--weights", type=float, nargs="+",
        default=[0.1, 0.25, 0.5, 1, 2, 4],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    if 0 not in args.offsets:
        raise ValueError("--offsets must contain 0")
    if not args.scared_ids and not args.servct:
        raise ValueError("choose --scared_ids and/or --servct")
    device = torch.device(f"cuda:{args.gpu}")
    encoder = load_fnet(args.ckpt, device)
    rng = np.random.default_rng(args.seed)
    sequences = scared_sequences(
        args.scared_ids, args.window, args.max_sequences
    )
    if args.servct:
        sequences.extend(serv_sequences(args.window))

    totals = {}
    per_sequence = []
    for index, sequence in enumerate(sequences):
        extracted = extract_sequence(
            sequence, encoder, args, rng, device
        )
        if extracted is None:
            print(f"{index + 1}/{len(sequences)} {sequence['name']}: skipped")
            continue
        row = {"name": sequence["name"], "metrics": {}}
        for name, costs in extracted.items():
            totals.setdefault(name, empty_counts())
            sequence_counts = empty_counts()
            add_counts(
                totals[name], costs, args.offsets.index(0)
            )
            add_counts(
                sequence_counts, costs, args.offsets.index(0)
            )
            row["metrics"][name] = summarize(sequence_counts)
        per_sequence.append(row)
        print(
            f"{index + 1}/{len(sequences)} {sequence['name']}: "
            f"{row['metrics']['single']['points']} points, "
            f"single {row['metrics']['single']['pairwise_auc']:.4f}, "
            f"mean {row['metrics']['mean']['pairwise_auc']:.4f}, "
            f"median {row['metrics']['median']['pairwise_auc']:.4f}"
        )

    output = {
        "config": vars(args),
        "aggregate": {
            name: summarize(counts) for name, counts in totals.items()
        },
        "sequences": per_sequence,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(output, handle, indent=2)
    print(json.dumps(output["aggregate"], indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
