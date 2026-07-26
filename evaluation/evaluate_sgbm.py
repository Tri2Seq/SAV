"""Classical SGBM baseline through the exact same SCARED harness.

Sanity control: a non-learned method scored on identical data, masks and metrics
tells us whether the benchmark as configured is trivially easy or genuinely hard,
which is what makes a learned model's number interpretable.

Runs on CPU so it can share the machine with GPU jobs.
"""

import argparse
import json
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--dataset_ids", type=int, nargs="*", default=None)
    p.add_argument("--sample_len", type=int, default=20)
    p.add_argument("--only_first_n", type=int, default=3)
    p.add_argument("--resize", type=int, default=512)
    p.add_argument("--max_seqs", type=int, default=-1)
    p.add_argument("--num_disp", type=int, default=192)
    p.add_argument("--out", default="results/scared_sgbm.json")
    args = p.parse_args()

    from stereoanyvideo.datasets.endo_datasets import SCAREDDataset

    ds = SCAREDDataset(
        split=args.split, dataset_ids=args.dataset_ids,
        sample_len=args.sample_len, only_first_n_samples=args.only_first_n,
    )
    nd = int(np.ceil(args.num_disp / 16) * 16)
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=nd, blockSize=7,
        P1=8 * 3 * 49, P2=32 * 3 * 49, uniquenessRatio=5,
        speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1,
    )

    n = len(ds) if args.max_seqs < 0 else min(len(ds), args.max_seqs)
    per_seq = []
    for i in tqdm(range(n), desc="sgbm"):
        s = ds[i]
        img = s["img"]
        gt = s["disp"][:, 0].abs().float()
        valid = s["valid_disp"][:, 0].bool()
        sf = 1.0
        if args.resize > 0:
            T, two, C, H, W = img.shape
            newH, newW = args.resize, int(round(W * args.resize / H))
            sf = newW / W
            img = F.interpolate(img.flatten(0, 1), (newH, newW), mode="bilinear",
                                align_corners=False).unflatten(0, (T, two))
            gt = F.interpolate(gt, (newH, newW), mode="nearest") * sf
            valid = F.interpolate(valid.unsqueeze(1).float(), (newH, newW),
                                  mode="nearest").squeeze(1).bool()

        preds = []
        for t in range(img.shape[0]):
            l = img[t, 0].permute(1, 2, 0).numpy().astype(np.uint8)
            r = img[t, 1].permute(1, 2, 0).numpy().astype(np.uint8)
            d = sgbm.compute(l, r).astype(np.float32) / 16.0
            preds.append(d)
        pred = torch.from_numpy(np.stack(preds))[:, None]

        # SGBM marks unmatched pixels negative; score only where it committed to
        # an answer AND ground truth exists, which flatters SGBM if anything.
        m = valid & (pred[:, 0] > 0) & (gt[:, 0] > 0)
        if m.sum() < 100:
            continue
        err = (pred - gt).abs()[:, 0][m]
        scale = float(s["depth2disp_scale"][0]) * sf
        dp = scale / pred[:, 0][m].clamp(min=1e-6)
        dg = scale / gt[:, 0][m].clamp(min=1e-6)
        keep = (dg > 1.0) & (dg < 1000.0)
        per_seq.append({
            "sequence": s["metadata"][0][0][0],
            "frames": int(gt.shape[0]),
            "epe_mean": float(err.mean()),
            "epe_bad_1px": float((err > 1).float().mean() * 100),
            "epe_bad_2px": float((err > 2).float().mean() * 100),
            "epe_bad_3px": float((err > 3).float().mean() * 100),
            "density": float(m.float().sum() / valid.float().sum()),
            "depth_mae_mm": float((dp[keep] - dg[keep]).abs().mean()),
        })

    summary = {}
    if per_seq:
        tot = sum(e["frames"] for e in per_seq)
        for k in per_seq[0]:
            if isinstance(per_seq[0][k], float):
                summary[k] = sum(e[k] * e["frames"] for e in per_seq) / tot
        summary["n_sequences"] = len(per_seq)
        summary["total_frames"] = tot

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"config": vars(args), "summary": summary,
                   "per_sequence": per_seq}, f, indent=2)
    print("\n===== SGBM summary =====")
    for k in sorted(summary):
        print(f"  {k:20s} {summary[k]}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
