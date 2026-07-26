"""Head-to-head StereoAnyVideo vs classical SGBM, binned by GT disparity,
on identical clips and identical pixels.

Motivation: on SCARED the video ground truth is the keyframe's structured-light
scan warped by kinematics, so it decays as the scope moves away (EPE 0.83 -> 2.58,
valid fraction 0.45 -> 0.20 from clip 0 to clip 20+). Restricting to early clips
keeps the GT trustworthy. Within that regime we ask a sharper question: does the
foundation model fail specifically at LARGE disparity (endoscopic close-range),
and does a classical matcher fail there too?

If SGBM holds up where StereoAnyVideo degrades, the failure is a property of the
learned model rather than of the data.
"""

import argparse
import json
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

cv2.setNumThreads(4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--dataset_ids", type=int, nargs="*", default=None)
    p.add_argument("--ckpt", default="./checkpoints/StereoAnyVideo_MIX.pth")
    p.add_argument("--sample_len", type=int, default=20)
    p.add_argument("--only_first_n", type=int, default=2,
                   help="clips per keyframe; keep small so GT stays reliable")
    p.add_argument("--resize", type=int, default=512)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--num_disp", type=int, default=192)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default="results/compare_by_disp.json")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    from stereoanyvideo.models.stereoanyvideo_model import StereoAnyVideoModel
    from stereoanyvideo.datasets.endo_datasets import SCAREDDataset

    model = StereoAnyVideoModel(model_weights=args.ckpt)
    model.eval()
    ds = SCAREDDataset(split=args.split, dataset_ids=args.dataset_ids,
                       sample_len=args.sample_len,
                       only_first_n_samples=args.only_first_n)
    nd = int(np.ceil(args.num_disp / 16) * 16)
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=nd, blockSize=7,
        P1=8 * 3 * 49, P2=32 * 3 * 49, uniquenessRatio=5,
        speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1)

    edges = [0, 16, 32, 48, 64, 80, 128]
    acc = {m: {i: {"n": 0, "abs": 0.0, "bad2": 0} for i in range(len(edges) - 1)}
           for m in ("model", "sgbm")}

    for idx in tqdm(range(len(ds)), desc="clips"):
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
            pm = model({"stereo_video": img}, iters=args.iters)["disparity"]
        pm = pm[:, :1].float().cuda()

        gt = s["disp"][:, 0].abs().float().cuda()
        valid = s["valid_disp"][:, 0].bool().cuda()
        if args.resize > 0:
            gt = F.interpolate(gt, pm.shape[-2:], mode="nearest") * sf
            valid = F.interpolate(valid.unsqueeze(1).float(), pm.shape[-2:],
                                  mode="nearest").squeeze(1).bool()
        k = min(pm.shape[0], gt.shape[0])
        pm, gt, valid = pm[:k], gt[:k], valid[:k]

        ps = []
        for t in range(k):
            l = img[t, 0].permute(1, 2, 0).numpy().astype(np.uint8)
            r = img[t, 1].permute(1, 2, 0).numpy().astype(np.uint8)
            ps.append(sgbm.compute(l, r).astype(np.float32) / 16.0)
        ps = torch.from_numpy(np.stack(ps))[:, None].cuda()

        # Score BOTH methods on exactly the same pixels: GT valid and SGBM
        # committed to an answer. Without the second condition SGBM is scored on
        # an easier subset than the model.
        common = valid.unsqueeze(1) & (gt > 0) & (ps > 0)
        for name, pred in (("model", pm), ("sgbm", ps)):
            e = (pred - gt).abs()
            for i in range(len(edges) - 1):
                b = common & (gt >= edges[i]) & (gt < edges[i + 1])
                nb = int(b.sum())
                if nb < 10:
                    continue
                acc[name][i]["n"] += nb
                acc[name][i]["abs"] += float(e[b].sum())
                acc[name][i]["bad2"] += int((e[b] > 2).sum())

    print("\n GT disp bin |        n | StereoAnyVideo EPE | SGBM EPE | SAV bad2 | SGBM bad2")
    print("-" * 82)
    rows = []
    for i in range(len(edges) - 1):
        a, b = acc["model"][i], acc["sgbm"][i]
        if a["n"] == 0:
            continue
        r = {
            "bin": f"[{edges[i]},{edges[i+1]})", "n": a["n"],
            "model_epe": a["abs"] / a["n"], "sgbm_epe": b["abs"] / max(b["n"], 1),
            "model_bad2": 100 * a["bad2"] / a["n"],
            "sgbm_bad2": 100 * b["bad2"] / max(b["n"], 1),
        }
        rows.append(r)
        print(f"  {r['bin']:>11} | {r['n']:>8} | {r['model_epe']:18.3f} | "
              f"{r['sgbm_epe']:8.3f} | {r['model_bad2']:7.2f}% | {r['sgbm_bad2']:8.2f}%")

    tot = sum(r["n"] for r in rows)
    if tot:
        print(f"\n  overall  model EPE {sum(r['model_epe']*r['n'] for r in rows)/tot:.3f}"
              f"   sgbm EPE {sum(r['sgbm_epe']*r['n'] for r in rows)/tot:.3f}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"config": vars(args), "bins": rows}, f, indent=2)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
