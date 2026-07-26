"""Standalone endoscopy stereo evaluation (no hydra, no pytorch3d C extension).

Two env constraints in `LAS` force this to be standalone:
  * hydra-core 1.1 is incompatible with Python 3.12 (mutable-default dataclass
    error), which breaks evaluation/evaluate.py;
  * pytorch3d 0.7.7's compiled _C is ABI-incompatible with torch 2.4.0, so
    evaluation/utils/eval_utils.py (imports pytorch3d.utils) cannot be imported.

The two metric functions used here are copied verbatim from eval_utils so numbers
stay directly comparable with StereoAnyVideo's reported protocol. RAFT-dependent
metrics (TCM/OPW/RTC) are omitted -- the raft-things.pth checkpoint is not present
in third_party/RAFT/models/.

Reports overall EPE / bad-px / temporal EPE plus a failure breakdown over specular,
textureless and disparity-magnitude regions.

Examples
--------
python evaluation/evaluate_endo.py --dataset scared --split test --sample_len 20 \
    --only_first_n 2 --out results/scared_zeroshot.json

python evaluation/evaluate_endo.py --dataset private --baseline 0.050 --qualitative \
    --sample_len 20 --only_first_n 1 --out results/private_qual.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def eval_endpoint_error_sequence(x, y, mask, crop=0, mask_thr=0.5, clamp_thr=1e-5):
    """Copied verbatim from evaluation/utils/eval_utils.py (which cannot be
    imported here, see module docstring)."""
    assert len(x.shape) == len(y.shape) == len(mask.shape) == 4
    assert x.shape[0] == y.shape[0] == mask.shape[0]
    if crop > 0:
        y, x, mask = (t[:, :, crop:-crop, crop:-crop] for t in (y, x, mask))

    y = y * (mask > mask_thr).float()
    x = x * (mask > mask_thr).float()
    y[torch.isnan(y)] = 0

    results = {}
    for epe_name in ("epe", "temp_epe"):
        if epe_name == "epe":
            endpoint_error = (mask * (x - y) ** 2).sum(dim=1).sqrt()
        else:
            delta_mask = mask[:-1] * mask[1:]
            endpoint_error = (
                (delta_mask * ((x[:-1] - x[1:]).abs() - (y[:-1] - y[1:]).abs()) ** 2)
                .sum(dim=1).sqrt()
            )
        nonzero = torch.count_nonzero(endpoint_error)
        results[f"{epe_name}_mean"] = (
            endpoint_error.sum() / torch.clamp(nonzero, clamp_thr)
        )[None]
        for thr in (0.5, 1, 2, 3):
            results[f"{epe_name}_bad_{thr}px"] = (
                (endpoint_error > thr).sum() / torch.clamp(nonzero, clamp_thr)
            )[None] * 100
    return results


def eval_TCC_sequence(x, y, mask, crop=0, mask_thr=0.5):
    """Copied verbatim from evaluation/utils/eval_utils.py."""
    from stereoanyvideo.evaluation.utils.ssim import SSIM

    assert len(x.shape) == len(y.shape) == len(mask.shape) == 4
    t = x.shape[0]
    if crop > 0:
        y, x, mask = (v[:, :, crop:-crop, crop:-crop] for v in (y, x, mask))
    y = y * (mask > mask_thr).float()
    x = x * (mask > mask_thr).float()
    x[torch.isnan(x)] = 0
    y[torch.isnan(y)] = 0

    ssim_loss = SSIM(1.0, nonnegative_ssim=True)
    delta_mask = mask[:-1] * mask[1:]
    tcc = 0
    for i in range(t - 1):
        tcc += ssim_loss(
            (torch.abs(x[i][None] - x[i + 1][None]) * delta_mask[i]).expand(-1, 3, -1, -1),
            (torch.abs(y[i][None] - y[i + 1][None]) * delta_mask[i]).expand(-1, 3, -1, -1),
        )
    return tcc / (t - 1)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["scared", "private"], default="scared")
    p.add_argument("--split", default="test")
    p.add_argument("--dataset_ids", type=int, nargs="*", default=None)
    p.add_argument("--baseline", default="0.050", help="private set baseline folder")
    p.add_argument(
        "--ckpt", default="./checkpoints/StereoAnyVideo_MIX.pth"
    )
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--sample_len", type=int, default=20)
    p.add_argument("--only_first_n", type=int, default=-1)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument(
        "--resize", type=int, default=0,
        help="resize to this height (0 = native resolution); disparity is scaled",
    )
    p.add_argument("--max_seqs", type=int, default=-1)
    p.add_argument("--qualitative", action="store_true",
                   help="images only, no GT metrics (private set)")
    p.add_argument("--viz_dir", default="")
    p.add_argument("--out", default="results/eval_endo.json")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--threads", type=int, default=4,
                   help="torch CPU threads; keep low when sharing the box")
    return p.parse_args()


def build_masks(img_left, disp_gt, valid):
    """Region masks for failure diagnosis. img_left uint8 (T,3,H,W) tensor."""
    im = img_left.float() / 255.0
    maxc = im.max(dim=1).values
    minc = im.min(dim=1).values
    value = maxc
    sat = (maxc - minc) / maxc.clamp(min=1e-6)
    # Specular highlight: bright and desaturated.
    specular = (value > 0.85) & (sat < 0.25)

    gray = im.mean(dim=1, keepdim=True)
    # Local contrast via std over a 9x9 window.
    mean = F.avg_pool2d(gray, 9, stride=1, padding=4)
    sq = F.avg_pool2d(gray * gray, 9, stride=1, padding=4)
    std = (sq - mean * mean).clamp(min=0).sqrt().squeeze(1)
    textureless = std < 0.02

    d = disp_gt.squeeze(1)
    masks = {
        "specular": specular & valid,
        "textureless": textureless & valid,
        "well_textured": (~textureless) & (~specular) & valid,
        "disp_lt_32": (d < 32) & valid,
        "disp_32_64": (d >= 32) & (d < 64) & valid,
        "disp_ge_64": (d >= 64) & valid,
    }
    return masks


def masked_epe(pred, gt, mask):
    """pred/gt: (T,1,H,W); mask: (T,H,W) bool."""
    if mask.sum() < 100:
        return None
    err = (pred - gt).abs().squeeze(1)[mask]
    return {
        "epe": float(err.mean()),
        "bad_1px": float((err > 1).float().mean() * 100),
        "bad_2px": float((err > 2).float().mean() * 100),
        "bad_3px": float((err > 3).float().mean() * 100),
        "n_px": int(mask.sum()),
    }


def main():
    args = parse_args()
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    # Metrics run on GPU; without this the CPU-side torch pools from several
    # concurrent eval jobs oversubscribe the box and dominate wall clock.
    torch.set_num_threads(args.threads)
    dev = "cuda"

    from stereoanyvideo.models.stereoanyvideo_model import StereoAnyVideoModel
    from stereoanyvideo.datasets.endo_datasets import (
        SCAREDDataset,
        PrivateNerfEndoDataset,
    )
    print(f"Loading model from {args.ckpt}")
    model = StereoAnyVideoModel(model_weights=args.ckpt)
    model.eval()

    if args.dataset == "scared":
        dataset = SCAREDDataset(
            split=args.split,
            dataset_ids=args.dataset_ids,
            sample_len=args.sample_len,
            only_first_n_samples=args.only_first_n,
            stride=args.stride,
        )
    else:
        dataset = PrivateNerfEndoDataset(
            baseline=args.baseline,
            sample_len=args.sample_len,
            only_first_n_samples=args.only_first_n,
        )

    n_seq = len(dataset) if args.max_seqs < 0 else min(len(dataset), args.max_seqs)
    per_seq = []
    region_acc = {}

    for idx in tqdm(range(n_seq), desc="sequences"):
        sample = dataset[idx]
        video = sample["img"]  # (T,2,3,H,W)
        seq_name = sample["metadata"][0][0][0]

        scale_factor = 1.0
        if args.resize > 0:
            T, two, C, H, W = video.shape
            newH = args.resize
            newW = int(round(W * newH / H))
            scale_factor = newW / W
            video = F.interpolate(
                video.flatten(0, 1), size=(newH, newW), mode="bilinear",
                align_corners=False,
            ).unflatten(0, (T, two))

        batch_dict = {"stereo_video": video}
        t0 = time.time()
        with torch.no_grad():
            preds = model(batch_dict, iters=args.iters)
        elapsed = time.time() - t0
        pred_disp = preds["disparity"][:, :1].float().to(dev)  # (T,1,H,W)

        if args.qualitative:
            per_seq.append({
                "sequence": seq_name, "frames": int(video.shape[0]),
                "sec_per_frame": elapsed / video.shape[0],
                "pred_disp_mean": float(pred_disp.mean()),
                "pred_disp_p95": float(np.percentile(pred_disp.numpy(), 95)),
            })
            if args.viz_dir:
                os.makedirs(args.viz_dir, exist_ok=True)
                np.save(os.path.join(args.viz_dir, f"{seq_name}_disp.npy"),
                        pred_disp.cpu().numpy().astype(np.float16))
            continue

        gt = sample["disp"][:, 0].abs().float().to(dev)   # (T,1,H,W)
        valid = sample["valid_disp"][:, 0].bool().to(dev)  # (T,H,W)
        # forward_batch_test slides a 20-frame kernel with stride 10 and trims
        # stride//2 frames per chunk edge, so it returns fewer frames than it was
        # given unless the clip length is a multiple of 20. Align everything.
        n_keep = min(pred_disp.shape[0], gt.shape[0])
        if pred_disp.shape[0] != gt.shape[0]:
            print(f"  [warn] {seq_name}: pred {pred_disp.shape[0]} vs gt "
                  f"{gt.shape[0]} frames, truncating to {n_keep}")
        pred_disp, gt, valid = pred_disp[:n_keep], gt[:n_keep], valid[:n_keep]
        if args.resize > 0:
            gt = F.interpolate(gt, size=pred_disp.shape[-2:], mode="nearest") * scale_factor
            valid = F.interpolate(
                valid.unsqueeze(1).float(), size=pred_disp.shape[-2:], mode="nearest"
            ).squeeze(1).bool()

        mask4 = valid.unsqueeze(1).float()
        res = eval_endpoint_error_sequence(pred_disp.clone(), gt.clone(), mask4)
        entry = {
            "sequence": seq_name,
            "frames": int(gt.shape[0]),
            "sec_per_frame": elapsed / gt.shape[0],
            "valid_frac": float(valid.float().mean()),
        }
        for k, v in res.items():
            entry[k] = float(v)

        # Depth metrics in mm, the standard SCARED reporting unit. Disparity was
        # scaled by scale_factor when resizing, so fx*B must be scaled to match.
        scale = float(sample["depth2disp_scale"][0]) * scale_factor
        depth_p = scale / pred_disp.clamp(min=1e-6)
        depth_g = scale / gt.clamp(min=1e-6)
        vm = valid.unsqueeze(1) & (gt > 0)
        dp, dg = depth_p[vm], depth_g[vm]
        # Guard against absurd depths from near-zero predicted disparity.
        keep = (dg > 1.0) & (dg < 1000.0)
        dp, dg = dp[keep], dg[keep]
        if dp.numel() > 100:
            err = (dp - dg).abs()
            entry["depth_mae_mm"] = float(err.mean())
            entry["depth_rmse_mm"] = float(((dp - dg) ** 2).mean().sqrt())
            entry["depth_abs_rel"] = float((err / dg).mean())
            ratio = torch.max(dp / dg, dg / dp)
            entry["depth_delta_1.05"] = float((ratio < 1.05).float().mean() * 100)

        try:
            entry["TCC"] = float(eval_TCC_sequence(depth_p, depth_g, mask4))
        except Exception as e:
            entry["TCC"] = None
            entry["TCC_error"] = str(e)

        left_u8 = (sample["img"][:n_keep, 0]).to(dev).to(torch.uint8)
        if args.resize > 0:
            left_u8 = F.interpolate(
                left_u8.float(), size=pred_disp.shape[-2:], mode="bilinear",
                align_corners=False,
            ).to(torch.uint8)
        masks = build_masks(left_u8, gt, valid)
        entry["regions"] = {}
        for name, m in masks.items():
            r = masked_epe(pred_disp, gt, m)
            entry["regions"][name] = r
            if r is not None:
                a = region_acc.setdefault(name, {"epe_sum": 0.0, "bad2_sum": 0.0, "n": 0})
                a["epe_sum"] += r["epe"] * r["n_px"]
                a["bad2_sum"] += r["bad_2px"] * r["n_px"]
                a["n"] += r["n_px"]

        per_seq.append(entry)
        if args.viz_dir:
            os.makedirs(args.viz_dir, exist_ok=True)
            np.save(os.path.join(args.viz_dir, f"{seq_name}_disp.npy"),
                    pred_disp.cpu().numpy().astype(np.float16))

    summary = {}
    if not args.qualitative and per_seq:
        keys = [k for k in per_seq[0] if isinstance(per_seq[0][k], float) and k != "sec_per_frame"]
        tot = sum(e["frames"] for e in per_seq)
        for k in keys:
            vals = [(e[k], e["frames"]) for e in per_seq if e.get(k) is not None]
            if vals:
                summary[k] = sum(v * n for v, n in vals) / sum(n for _, n in vals)
        summary["total_frames"] = tot
        summary["n_sequences"] = len(per_seq)
        summary["regions"] = {
            name: {
                "epe": a["epe_sum"] / a["n"],
                "bad_2px": a["bad2_sum"] / a["n"],
                "n_px": a["n"],
            }
            for name, a in region_acc.items() if a["n"] > 0
        }

    out = {
        "config": vars(args),
        "summary": summary,
        "per_sequence": per_seq,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)

    print("\n===== Summary =====")
    if summary:
        for k in sorted(summary):
            if k != "regions":
                print(f"  {k:28s} {summary[k]}")
        print("  --- region breakdown (EPE / bad-2px / #px) ---")
        for name, r in summary.get("regions", {}).items():
            print(f"  {name:20s} EPE {r['epe']:7.3f}   bad2 {r['bad_2px']:6.2f}%   "
                  f"{r['n_px']/1e6:.1f}M px")
    else:
        for e in per_seq:
            print(" ", e)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
