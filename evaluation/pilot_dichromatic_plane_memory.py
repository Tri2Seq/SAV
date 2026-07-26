"""Pilot a video-identifiable dichromatic plane memory (DPM).

For one material point, the dichromatic reflection model places linear-RGB
observations in span(diffuse colour, illuminant colour).  A single stereo pair
cannot identify that plane: two RGB vectors always have rank at most two.
Across video, however, independently tracked left/right observations of the
same material point should recover the same plane, while a wrong disparity
usually initializes the right track on a different material.

Ground-truth disparity is used only in the anchor frame to label candidate
paths.  Subsequent left and right paths are propagated independently by optical
flow, so no per-frame GT enters the temporal score.
"""

import argparse
import json
import os

import cv2
import numpy as np
import torch

from evaluation.probe_temporal_transport_consensus import (
    add_counts,
    compute_tracks,
    empty_counts,
    encode_pair,
    load_fnet,
    resize_disparity,
    resize_frame,
    resize_valid_mask,
    sample_feature,
    sample_numpy,
    scared_sequences,
    serv_sequences,
    summarize,
)


def linear_rgb(image, gamma):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    rgb = cv2.medianBlur(rgb, 3).astype(np.float32) / 255.0
    return np.power(rgb, gamma)


def plane_statistics(observations):
    """Return plane normal and ascending scatter eigenvalues."""
    scatter = torch.einsum(
        "...tc,...td->...cd", observations, observations
    ) / observations.shape[-2]
    eigenvalues, eigenvectors = torch.linalg.eigh(scatter)
    normal = eigenvectors[..., :, 0]
    return normal, eigenvalues


def candidate_zscore(cost):
    return (
        cost - cost.mean(dim=1, keepdim=True)
    ) / cost.std(dim=1, keepdim=True).clamp(min=1e-5)


def extract_sequence(sequence, encoder, args, rng, device):
    images_l = [resize_frame(path, args.width) for path in sequence["left"]]
    images_r = [resize_frame(path, args.width) for path in sequence["right"]]
    disparity = resize_disparity(
        sequence["disparity"][0], args.width, sequence["disp_scale"]
    )
    occlusion_path = (
        sequence["occlusion"][0] if sequence["occlusion"] else ""
    )
    valid = (disparity > 0) & resize_valid_mask(
        occlusion_path, disparity.shape[1], disparity.shape
    )

    yy, xx = np.nonzero(valid)
    max_offset = max(abs(offset) for offset in args.offsets)
    true_right_x = xx.astype(np.float32) - disparity[yy, xx]
    keep = (
        (xx >= 8) & (xx < disparity.shape[1] - 8)
        & (yy >= 8) & (yy < disparity.shape[0] - 8)
        & (true_right_x >= max_offset + 8)
        & (true_right_x < disparity.shape[1] - max_offset - 8)
    )
    points_l = np.stack((xx[keep], yy[keep]), axis=-1).astype(np.float32)
    anchor_disp = disparity[yy[keep], xx[keep]]
    if points_l.shape[0] > args.points_per_sequence * 4:
        chosen = rng.choice(
            points_l.shape[0], args.points_per_sequence * 4, replace=False
        )
        points_l = points_l[chosen]
        anchor_disp = anchor_disp[chosen]

    tracks_l, reliable_l = compute_tracks(
        images_l, points_l, args.cycle_threshold
    )
    candidates_r = []
    for offset in args.offsets:
        points_r = points_l.copy()
        points_r[:, 0] -= anchor_disp + offset
        candidates_r.append(points_r)
    candidates_r = np.stack(candidates_r, axis=1)
    point_count, candidate_count = candidates_r.shape[:2]
    tracks_r, reliable_r = compute_tracks(
        images_r, candidates_r.reshape(-1, 2), args.cycle_threshold
    )
    tracks_r = tracks_r.reshape(
        args.window, point_count, candidate_count, 2
    )
    reliable_r = reliable_r.reshape(point_count, candidate_count)
    common = reliable_l & reliable_r.all(axis=1)
    tracks_l = tracks_l[:, common]
    tracks_r = tracks_r[:, common]
    if tracks_l.shape[1] < args.min_points:
        print(
            f"{sequence['name']}: only {tracks_l.shape[1]} common "
            "left/right candidate tracks"
        )
        return None
    if tracks_l.shape[1] > args.points_per_sequence:
        chosen = rng.choice(
            tracks_l.shape[1], args.points_per_sequence, replace=False
        )
        tracks_l = tracks_l[:, chosen]
        tracks_r = tracks_r[:, chosen]

    left_features = []
    right_features = []
    left_rgb = []
    right_rgb = []
    for time, (image_l, image_r) in enumerate(zip(images_l, images_r)):
        feature_l, feature_r = encode_pair(
            encoder, image_l, image_r, device
        )
        left_features.append(
            sample_feature(feature_l, tracks_l[time], image_l.shape)
        )
        right_features.append(torch.stack([
            sample_feature(
                feature_r, tracks_r[time, :, candidate], image_r.shape
            )
            for candidate in range(candidate_count)
        ], dim=1))

        rgb_l = linear_rgb(image_l, args.gamma)
        rgb_r = linear_rgb(image_r, args.gamma)
        left_rgb.append(sample_numpy(rgb_l, tracks_l[time]))
        right_rgb.append(np.stack([
            sample_numpy(rgb_r, tracks_r[time, :, candidate])
            for candidate in range(candidate_count)
        ], axis=1))

    left_feature = torch.stack(left_features, dim=0)
    right_feature = torch.stack(right_features, dim=0)
    feature_cost = 1.0 - (
        right_feature * left_feature[:, :, None]
    ).sum(dim=-1)

    observations_l = torch.from_numpy(
        np.stack(left_rgb, axis=0)
    ).float().permute(1, 0, 2).to(device)
    observations_r = torch.from_numpy(
        np.stack(right_rgb, axis=0)
    ).float().permute(1, 2, 0, 3).to(device)
    normal_l, eigen_l = plane_statistics(observations_l)
    normal_r, eigen_r = plane_statistics(observations_r)
    plane_angle = 1.0 - torch.abs(torch.einsum(
        "pc,pjc->pj", normal_l, normal_r
    ))
    planar_l = eigen_l[:, 0] / eigen_l[:, 1].clamp(min=1e-6)
    planar_r = eigen_r[:, :, 0] / eigen_r[:, :, 1].clamp(min=1e-6)
    plane_cost = (
        plane_angle
        + args.planarity_weight * (planar_l[:, None] + planar_r)
    )
    excitation = eigen_l[:, 1] / eigen_l[:, 2].clamp(min=1e-6)
    gate = (
        (excitation > args.min_excitation)
        & (planar_l < args.max_planarity)
    )

    single = feature_cost[-1]
    temporal_mean = feature_cost.mean(dim=0)
    temporal_median = feature_cost.median(dim=0).values
    baseline_z = candidate_zscore(temporal_median)
    plane_z = candidate_zscore(plane_cost)
    scores = {
        "single": single,
        "temporal_mean": temporal_mean,
        "temporal_median": temporal_median,
        "plane": plane_cost,
    }
    for weight in args.weights:
        scores[f"dpm_{weight:g}"] = (
            baseline_z + weight * gate[:, None] * plane_z
        )
    return {
        "scores": {
            name: value.detach().cpu().numpy()
            for name, value in scores.items()
        },
        "gate": gate.detach().cpu().numpy(),
        "excitation": excitation.detach().cpu().numpy(),
        "planarity": planar_l.detach().cpu().numpy(),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="./checkpoints/StereoAnyVideo_MIX.pth")
    parser.add_argument("--scared_ids", type=int, nargs="*", default=[])
    parser.add_argument("--servct", action="store_true")
    parser.add_argument("--window", type=int, default=7)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--max_sequences", type=int, default=0)
    parser.add_argument("--points_per_sequence", type=int, default=3000)
    parser.add_argument("--min_points", type=int, default=100)
    parser.add_argument("--cycle_threshold", type=float, default=2.0)
    parser.add_argument(
        "--offsets", type=float, nargs="+",
        default=[-4, -2, -1, -0.5, 0, 0.5, 1, 2, 4],
    )
    parser.add_argument("--gamma", type=float, default=2.2)
    parser.add_argument("--min_excitation", type=float, default=0.04)
    parser.add_argument("--max_planarity", type=float, default=0.35)
    parser.add_argument("--planarity_weight", type=float, default=0.25)
    parser.add_argument(
        "--weights", type=float, nargs="+",
        default=[0.05, 0.1, 0.25, 0.5, 1, 2],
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
    gated_totals = {}
    total_points = 0
    total_gated = 0
    per_sequence = []
    for index, sequence in enumerate(sequences):
        extracted = extract_sequence(
            sequence, encoder, args, rng, device
        )
        if extracted is None:
            print(f"{index + 1}/{len(sequences)} {sequence['name']}: skipped")
            continue
        gate = extracted["gate"]
        total_points += int(gate.size)
        total_gated += int(gate.sum())
        row = {
            "name": sequence["name"],
            "points": int(gate.size),
            "gate_fraction": float(gate.mean()),
            "metrics": {},
            "gated_metrics": {},
        }
        for name, costs in extracted["scores"].items():
            totals.setdefault(name, empty_counts())
            gated_totals.setdefault(name, empty_counts())
            sequence_counts = empty_counts()
            gated_sequence_counts = empty_counts()
            correct_index = args.offsets.index(0)
            add_counts(totals[name], costs, correct_index)
            add_counts(sequence_counts, costs, correct_index)
            if gate.any():
                add_counts(gated_totals[name], costs[gate], correct_index)
                add_counts(
                    gated_sequence_counts, costs[gate], correct_index
                )
            row["metrics"][name] = summarize(sequence_counts)
            row["gated_metrics"][name] = summarize(gated_sequence_counts)
        per_sequence.append(row)
        print(
            f"{index + 1}/{len(sequences)} {sequence['name']}: "
            f"{row['points']} points, gate {row['gate_fraction']:.3f}, "
            f"median {row['metrics']['temporal_median']['pairwise_auc']:.4f}, "
            f"plane {row['gated_metrics']['plane']['pairwise_auc']:.4f}"
        )

    output = {
        "config": vars(args),
        "gate_fraction": total_gated / max(total_points, 1),
        "aggregate": {
            name: summarize(counts) for name, counts in totals.items()
        },
        "gated_aggregate": {
            name: summarize(counts)
            for name, counts in gated_totals.items()
        },
        "sequences": per_sequence,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(output, handle, indent=2)
    print(json.dumps({
        "gate_fraction": output["gate_fraction"],
        "aggregate": output["aggregate"],
        "gated_aggregate": output["gated_aggregate"],
    }, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
