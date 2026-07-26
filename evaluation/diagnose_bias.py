"""Is StereoAnyVideo's SCARED error a systematic scale bias or random noise?

Reports SIGNED error (pred - gt) binned by GT disparity, plus a robust global
fit pred ~ a*gt + b. A large negative slope deviation means the model compresses
disparity -- a domain/scale failure, which is fixable. Scatter of the residual
around the fit means genuine matching failure, which is not.
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--dataset_ids", type=int, nargs="*", default=None)
    p.add_argument("--ckpt", default="./checkpoints/StereoAnyVideo_MIX.pth")
    p.add_argument("--sample_len", type=int, default=20)
    p.add_argument("--only_first_n", type=int, default=3)
    p.add_argument("--resize", type=int, default=512)
    p.add_argument("--max_seqs", type=int, default=40)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default="results/bias_diag.json")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    from stereoanyvideo.models.stereoanyvideo_model import StereoAnyVideoModel
    from stereoanyvideo.datasets.endo_datasets import SCAREDDataset

    model = StereoAnyVideoModel(model_weights=args.ckpt)
    model.eval()
    ds = SCAREDDataset(split=args.split, dataset_ids=args.dataset_ids,
                       sample_len=args.sample_len,
                       only_first_n_samples=args.only_first_n)

    edges = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 128]
    acc = {i: {"n": 0, "sum_signed": 0.0, "sum_abs": 0.0, "sum_gt": 0.0,
               "sum_pred": 0.0} for i in range(len(edges) - 1)}
    xs, ys = [], []

    n = min(len(ds), args.max_seqs) if args.max_seqs > 0 else len(ds)
    step = max(1, len(ds) // n)
    picks = list(range(0, len(ds), step))[:n]

    for idx in tqdm(picks, desc="clips"):
        s = ds[idx]
        img = s["img"]
        T, two, C, H, W = img.shape
        sf = 1.0
        if args.resize > 0:
            newH, newW = args.resize, int(round(W * args.resize / H))
            sf = newW / W
            img = F.interpolate(img.flatten(0, 1), (newH, newW), mode="bilinear",
                                align_corners=False).unflatten(0, (T, two))
        with torch.no_grad():
            pred = model({"stereo_video": img}, iters=args.iters)["disparity"]
        pred = pred[:, :1].float().cuda()
        gt = s["disp"][:, 0].abs().float().cuda()
        valid = s["valid_disp"][:, 0].bool().cuda()
        if args.resize > 0:
            gt = F.interpolate(gt, pred.shape[-2:], mode="nearest") * sf
            valid = F.interpolate(valid.unsqueeze(1).float(), pred.shape[-2:],
                                  mode="nearest").squeeze(1).bool()
        k = min(pred.shape[0], gt.shape[0])
        pred, gt, valid = pred[:k], gt[:k], valid[:k]

        m = valid.unsqueeze(1) & (gt > 0)
        pv, gv = pred[m], gt[m]
        sel = torch.randperm(pv.numel(), device=pv.device)[:20000]
        xs.append(gv[sel].cpu().numpy())
        ys.append(pv[sel].cpu().numpy())
        for i in range(len(edges) - 1):
            b = (gv >= edges[i]) & (gv < edges[i + 1])
            if b.sum() < 10:
                continue
            d = (pv[b] - gv[b])
            a = acc[i]
            a["n"] += int(b.sum())
            a["sum_signed"] += float(d.sum())
            a["sum_abs"] += float(d.abs().sum())
            a["sum_gt"] += float(gv[b].sum())
            a["sum_pred"] += float(pv[b].sum())

    x = np.concatenate(xs)
    y = np.concatenate(ys)
    A = np.stack([x, np.ones_like(x)], 1)
    slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
    corr = float(np.corrcoef(x, y)[0, 1])

    print("\n GT disp bin |      n | mean GT | mean pred | signed err |  |err|")
    print("-" * 68)
    rows = []
    for i in range(len(edges) - 1):
        a = acc[i]
        if a["n"] == 0:
            continue
        r = {
            "bin": f"[{edges[i]},{edges[i+1]})", "n": a["n"],
            "mean_gt": a["sum_gt"] / a["n"], "mean_pred": a["sum_pred"] / a["n"],
            "signed_err": a["sum_signed"] / a["n"], "abs_err": a["sum_abs"] / a["n"],
        }
        rows.append(r)
        print(f"  {r['bin']:>11} | {r['n']:>6} | {r['mean_gt']:7.2f} | "
              f"{r['mean_pred']:9.2f} | {r['signed_err']:+10.3f} | {r['abs_err']:6.3f}")

    print(f"\n  robust fit: pred = {slope:.4f} * gt + {intercept:+.3f}   (r = {corr:.4f})")
    print(f"  -> slope {'<' if slope < 1 else '>'} 1 means the model "
          f"{'COMPRESSES' if slope < 1 else 'EXPANDS'} disparity by "
          f"{abs(1-slope)*100:.1f}%")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"config": vars(args), "bins": rows,
                   "fit": {"slope": float(slope), "intercept": float(intercept),
                           "corr": corr}}, f, indent=2)
    np.savez_compressed(args.out.replace(".json", "_scatter.npz"),
                        gt=x.astype(np.float16), pred=y.astype(np.float16))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
