"""Frozen-feature ranking pilot for a latent light-transport stereo cost.

The pilot compares three trainable matching heads with the same frozen
StereoAnyVideo fnet features:

1. generic: an unconstrained pair scorer;
2. geometry: the same scorer with candidate-geometry descriptors;
3. transport: a constrained mixture likelihood whose grouped affine feature
   transports are conditioned on the left feature and candidate geometry.

The experiment is deliberately smaller than an end-to-end model.  Its purpose is
to decide whether the proposed transport structure improves true-match ranking
over equal-input generic scorers before modifying StereoAnyVideo itself.
"""

import argparse
import json
import os
from glob import glob

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


SCARED_ROOT = "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared_processed"
SERV_ROOT = "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/SERV-ALL"
SCARED_DISP_SCALE = 128.0
SERV_DISP_SCALE = 256.0


def read_projection(calibration_path):
    with open(calibration_path) as handle:
        calibration = json.load(handle)
    p1 = np.asarray(calibration["P1"]["data"], np.float32).reshape(3, 4)
    p2 = np.asarray(calibration["P2"]["data"], np.float32).reshape(3, 4)
    fx, fy = float(p1[0, 0]), float(p1[1, 1])
    cx, cy = float(p1[0, 2]), float(p1[1, 2])
    baseline = abs(float(p2[0, 3]) / fx)
    return fx, fy, cx, cy, baseline


def scared_items(dataset_ids, max_frames):
    per_dataset = []
    for dataset_id in dataset_ids:
        dataset_items = []
        pattern = os.path.join(
            SCARED_ROOT, f"dataset_{dataset_id}", "keyframe_*"
        )
        for keyframe in sorted(glob(pattern)):
            left = sorted(glob(os.path.join(keyframe, "data/left_rectified/*.png")))
            right = sorted(glob(os.path.join(keyframe, "data/right_rectified/*.png")))
            disp = sorted(glob(os.path.join(keyframe, "data/disparity/*.png")))
            calib = os.path.join(keyframe, "stereo_calib.json")
            for index in range(min(2, len(left), len(right), len(disp))):
                dataset_items.append({
                    "name": f"scared_d{dataset_id}_{os.path.basename(keyframe)}_{index}",
                    "left": left[index],
                    "right": right[index],
                    "disp": disp[index],
                    "calib": calib,
                    "disp_scale": SCARED_DISP_SCALE,
                    "occ": "",
                })
        per_dataset.append(dataset_items)

    items = []
    for frame_index in range(max(map(len, per_dataset), default=0)):
        for dataset_items in per_dataset:
            if frame_index < len(dataset_items):
                items.append(dataset_items[frame_index])
                if 0 < max_frames <= len(items):
                    return items
    return items


def serv_items(max_frames):
    items = []
    for experiment in ("Experiment_1", "Experiment_2"):
        pattern = os.path.join(SERV_ROOT, experiment, "Left_rectified/*.png")
        for left_path in sorted(glob(pattern)):
            index = os.path.splitext(os.path.basename(left_path))[0]
            items.append({
                "name": f"servct_{experiment}_{index}",
                "left": left_path,
                "right": os.path.join(
                    SERV_ROOT, experiment, "Right_rectified", f"{index}.png"
                ),
                "disp": os.path.join(
                    SERV_ROOT, experiment, "Ground_truth_CT/Disparity",
                    f"{index}.png",
                ),
                "calib": os.path.join(
                    SERV_ROOT, experiment, "Rectified_calibration",
                    f"{index}.json",
                ),
                "disp_scale": SERV_DISP_SCALE,
                "occ": os.path.join(
                    SERV_ROOT, experiment, "Ground_truth_CT/OcclusionL",
                    f"{index}.png",
                ),
            })
            if 0 < max_frames <= len(items):
                return items
    return items


def load_fnet(checkpoint, device):
    from stereoanyvideo.models.core.extractor import BasicEncoder

    encoder = BasicEncoder(
        output_dim=96, norm_fn="instance", dropout=0
    ).to(device)
    checkpoint_data = torch.load(checkpoint, map_location="cpu")
    state = checkpoint_data.get("model", checkpoint_data)
    prefix = "fnet."
    fnet_state = {
        key[len(prefix):]: value
        for key, value in state.items() if key.startswith(prefix)
    }
    encoder.load_state_dict(fnet_state, strict=True)
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return encoder


def encode_pair(encoder, image_l, image_r, device):
    rgb_l = cv2.cvtColor(image_l, cv2.COLOR_BGR2RGB)
    rgb_r = cv2.cvtColor(image_r, cv2.COLOR_BGR2RGB)
    images = np.stack((rgb_l, rgb_r)).astype(np.float32) / 255.0
    tensor = torch.from_numpy(images).permute(0, 3, 1, 2).to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    with torch.no_grad():
        features = encoder((tensor - mean) / std)
        features = F.normalize(features.float(), dim=1)
    return features[0], features[1]


def sample_feature(feature, x, y, image_width, image_height):
    grid_x = 2.0 * x / max(image_width - 1, 1) - 1.0
    grid_y = 2.0 * y / max(image_height - 1, 1) - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1)[None, :, None, :]
    sampled = F.grid_sample(
        feature[None], grid, mode="bilinear", padding_mode="zeros",
        align_corners=True,
    )
    return sampled[0, :, :, 0].transpose(0, 1)


def geometry_descriptors(x, y, candidate_disp, projection, width, height):
    fx, fy, cx, cy, baseline = projection
    z = fx * baseline / candidate_disp.clamp(min=0.5)
    point_x = (x - cx) * z / fx
    point_y = (y - cy) * z / fy
    point = torch.stack((point_x, point_y, z), dim=-1)

    left_view = F.normalize(point, dim=-1)
    right_point = point - point.new_tensor([baseline, 0.0, 0.0])
    right_view = F.normalize(right_point, dim=-1)
    light_point = point - point.new_tensor([0.5 * baseline, 0.0, 0.0])
    light_dir = F.normalize(light_point, dim=-1)
    return torch.stack((
        x / width * 2.0 - 1.0,
        y / height * 2.0 - 1.0,
        candidate_disp / width,
        torch.log(z.clamp(min=1e-3)) / 8.0,
        (left_view * right_view).sum(dim=-1),
        (left_view * light_dir).sum(dim=-1),
        (right_view * light_dir).sum(dim=-1),
            torch.full_like(x, baseline / 10.0),
    ), dim=-1)


def extract_item(item, encoder, args, rng, device):
    image_l = cv2.imread(item["left"])
    image_r = cv2.imread(item["right"])
    raw_disp = cv2.imread(item["disp"], cv2.IMREAD_UNCHANGED)
    if image_l is None or image_r is None or raw_disp is None:
        return None
    disparity = raw_disp.astype(np.float32) / item["disp_scale"]
    valid = disparity > 0
    if item["occ"]:
        occlusion = cv2.imread(item["occ"])
        if occlusion is not None:
            valid &= occlusion.max(axis=2) < 40

    height, width = disparity.shape
    max_offset = max(abs(value) for value in args.offsets)
    yy, xx = np.nonzero(valid)
    if yy.size == 0:
        return None
    true_x = xx.astype(np.float32) - disparity[yy, xx]
    keep = (
        (xx > 4) & (xx < width - 4) &
        (yy > 4) & (yy < height - 4) &
        (true_x > max_offset + 4) &
        (true_x < width - max_offset - 4)
    )
    yy, xx, true_x = yy[keep], xx[keep], true_x[keep]
    if yy.size < args.min_points:
        return None
    if yy.size > args.points_per_frame:
        chosen = rng.choice(yy.size, args.points_per_frame, replace=False)
        yy, xx, true_x = yy[chosen], xx[chosen], true_x[chosen]

    feature_l, feature_r = encode_pair(
        encoder, image_l, image_r, device
    )
    x = torch.from_numpy(xx.astype(np.float32)).to(device)
    y = torch.from_numpy(yy.astype(np.float32)).to(device)
    disp = torch.from_numpy(disparity[yy, xx]).to(device)
    left = sample_feature(feature_l, x, y, width, height)

    projection = read_projection(item["calib"])
    right_candidates = []
    geometry_candidates = []
    for offset in args.offsets:
        candidate_disp = disp + float(offset)
        right_x = x - candidate_disp
        right_candidates.append(
            sample_feature(feature_r, right_x, y, width, height)
        )
        geometry_candidates.append(
            geometry_descriptors(
                x, y, candidate_disp, projection, width, height
            )
        )
    right = torch.stack(right_candidates, dim=1)
    geometry = torch.stack(geometry_candidates, dim=1)
    return {
        "left": left.cpu().half(),
        "right": right.cpu().half(),
        "geometry": geometry.cpu().half(),
    }


def build_split(items, encoder, args, seed, device):
    rng = np.random.default_rng(seed)
    extracted = []
    for index, item in enumerate(items):
        sample = extract_item(item, encoder, args, rng, device)
        if sample is not None:
            extracted.append(sample)
            print(
                f"features {index + 1:3d}/{len(items):3d}: {item['name']} "
                f"({sample['left'].shape[0]} points)"
            )
    if not extracted:
        raise RuntimeError("No valid feature samples were extracted")
    return {
        key: torch.cat([sample[key] for sample in extracted], dim=0)
        for key in ("left", "right", "geometry")
    }


class PairScorer(nn.Module):
    def __init__(self, feature_dim, geometry_dim=0, hidden_dim=192):
        super().__init__()
        input_dim = 4 * feature_dim + geometry_dim
        self.geometry_dim = geometry_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, left, right, geometry):
        repeated_left = left[:, None].expand_as(right)
        pieces = [
            repeated_left, right, (repeated_left - right).abs(),
            repeated_left * right,
        ]
        if self.geometry_dim:
            pieces.append(geometry)
        return self.network(torch.cat(pieces, dim=-1)).squeeze(-1)


class MixtureTransportScorer(nn.Module):
    def __init__(
        self, feature_dim, geometry_dim, groups=12, modes=3, hidden_dim=192
    ):
        super().__init__()
        if feature_dim % groups:
            raise ValueError("feature_dim must be divisible by groups")
        self.feature_dim = feature_dim
        self.groups = groups
        self.group_size = feature_dim // groups
        self.modes = modes
        outputs_per_mode = 3 * groups + 1
        self.hypernetwork = nn.Sequential(
            nn.Linear(feature_dim + geometry_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, modes * outputs_per_mode),
        )

    def forward(self, left, right, geometry):
        batch, candidates, _ = right.shape
        repeated_left = left[:, None].expand(-1, candidates, -1)
        parameters = self.hypernetwork(
            torch.cat((repeated_left, geometry), dim=-1)
        )
        parameters = parameters.view(
            batch, candidates, self.modes, 3 * self.groups + 1
        )
        scale_raw, bias_raw, logvar_raw, mixture = torch.split(
            parameters, [self.groups, self.groups, self.groups, 1], dim=-1
        )
        scale = 1.0 + 0.5 * torch.tanh(scale_raw)
        bias = 0.25 * torch.tanh(bias_raw)
        logvar = 2.0 * torch.tanh(logvar_raw)

        right_grouped = right.view(
            batch, candidates, 1, self.groups, self.group_size
        )
        left_grouped = repeated_left.view(
            batch, candidates, 1, self.groups, self.group_size
        )
        transported = (
            scale[..., None] * right_grouped + bias_raw.new_tensor(1.0)
            * bias[..., None]
        )
        residual = left_grouped - transported
        nll = (
            residual.square() * torch.exp(-logvar[..., None])
            + logvar[..., None]
        ).mean(dim=(-1, -2))
        log_weights = F.log_softmax(mixture.squeeze(-1), dim=-1)
        return torch.logsumexp(log_weights - 0.5 * nll, dim=-1)


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def ranking_metrics(logits, correct_index):
    correct = logits[:, correct_index]
    negative_mask = torch.ones(
        logits.shape[1], dtype=torch.bool, device=logits.device
    )
    negative_mask[correct_index] = False
    negatives = logits[:, negative_mask]
    return {
        "top1": float((logits.argmax(dim=1) == correct_index).float().mean()),
        "pairwise_auc": float((correct[:, None] > negatives).float().mean()),
        "margin": float((correct - negatives.max(dim=1).values).mean()),
    }


@torch.no_grad()
def evaluate(model, split, args, device):
    model.eval()
    outputs = []
    for start in range(0, split["left"].shape[0], args.eval_batch_size):
        end = start + args.eval_batch_size
        left = split["left"][start:end].float().to(device)
        right = split["right"][start:end].float().to(device)
        geometry = split["geometry"][start:end].float().to(device)
        outputs.append(model(left, right, geometry).cpu())
    logits = torch.cat(outputs)
    return ranking_metrics(logits, args.offsets.index(0))


def train_model(model, train, args, seed, device):
    torch.manual_seed(seed)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    generator = torch.Generator().manual_seed(seed)
    n = train["left"].shape[0]
    model.train()
    for step in range(args.steps):
        indices = torch.randint(
            n, (args.batch_size,), generator=generator
        )
        left = train["left"][indices].float().to(device)
        right = train["right"][indices].float().to(device)
        geometry = train["geometry"][indices].float().to(device)
        logits = model(left, right, geometry)
        target = torch.full(
            (indices.shape[0],), args.offsets.index(0),
            dtype=torch.long, device=device,
        )
        loss = F.cross_entropy(logits, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (step + 1) % args.log_every == 0:
            metrics = ranking_metrics(logits.detach(), args.offsets.index(0))
            print(
                f"step {step + 1:5d}/{args.steps}  loss {loss.item():.4f}  "
                f"top1 {metrics['top1']:.4f}  auc {metrics['pairwise_auc']:.4f}"
            )
    return model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="./checkpoints/StereoAnyVideo_MIX.pth")
    parser.add_argument(
        "--offsets", type=int, nargs="+",
        default=[-8, -4, -2, -1, 0, 1, 2, 4, 8],
    )
    parser.add_argument("--train_frames", type=int, default=40)
    parser.add_argument("--test_frames", type=int, default=16)
    parser.add_argument("--serv_frames", type=int, default=16)
    parser.add_argument("--points_per_frame", type=int, default=1500)
    parser.add_argument("--min_points", type=int, default=500)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--eval_batch_size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--hidden_dim", type=int, default=192)
    parser.add_argument("--groups", type=int, default=12)
    parser.add_argument("--modes", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=500)
    parser.add_argument("--out", default="results/ltmv_ranking_pilot.json")
    return parser.parse_args()


def main():
    args = parse_args()
    if 0 not in args.offsets:
        raise ValueError("--offsets must include 0")
    device = torch.device(f"cuda:{args.gpu}")
    torch.set_num_threads(4)
    encoder = load_fnet(args.ckpt, device)

    print("Extracting frozen fnet features")
    train = build_split(
        scared_items(range(1, 8), args.train_frames),
        encoder, args, 1, device,
    )
    scared_test = build_split(
        scared_items((8, 9), args.test_frames),
        encoder, args, 2, device,
    )
    serv_test = build_split(
        serv_items(args.serv_frames), encoder, args, 3, device,
    )
    feature_dim = train["left"].shape[-1]
    geometry_dim = train["geometry"].shape[-1]

    dot_model = lambda left, right, geometry: (
        left[:, None] * right
    ).sum(dim=-1)
    baseline = {
        "scared": ranking_metrics(
            dot_model(
                scared_test["left"].float(),
                scared_test["right"].float(),
                scared_test["geometry"].float(),
            ),
            args.offsets.index(0),
        ),
        "servct": ranking_metrics(
            dot_model(
                serv_test["left"].float(),
                serv_test["right"].float(),
                serv_test["geometry"].float(),
            ),
            args.offsets.index(0),
        ),
    }
    print(f"dot baseline: {baseline}")

    all_runs = []
    for seed in args.seeds:
        constructors = {
            "generic": lambda: PairScorer(
                feature_dim, 0, args.hidden_dim
            ),
            "geometry": lambda: PairScorer(
                feature_dim, geometry_dim, args.hidden_dim
            ),
            "transport": lambda: MixtureTransportScorer(
                feature_dim, geometry_dim, args.groups, args.modes,
                args.hidden_dim,
            ),
        }
        for name, constructor in constructors.items():
            print(f"\nTraining {name}, seed {seed}")
            model = constructor()
            params = parameter_count(model)
            train_model(model, train, args, seed, device)
            run = {
                "name": name,
                "seed": seed,
                "parameters": params,
                "scared": evaluate(model, scared_test, args, device),
                "servct": evaluate(model, serv_test, args, device),
            }
            all_runs.append(run)
            print(run)

    output = {
        "config": vars(args),
        "split_sizes": {
            "train": int(train["left"].shape[0]),
            "scared_test": int(scared_test["left"].shape[0]),
            "servct_test": int(serv_test["left"].shape[0]),
        },
        "dot_baseline": baseline,
        "runs": all_runs,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as handle:
        json.dump(output, handle, indent=2)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
