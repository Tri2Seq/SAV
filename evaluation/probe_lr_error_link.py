"""Probe B-v2, Q3: does stereo error concentrate where L/R photometry disagrees?

Q1/Q2 established that brightness constancy is violated between the stereo pair
(median 12.5% intensity difference at GT-correct matches, 97.3% of the variance
spatially varying so global gain correction cannot remove it).

That only matters if it CAUSES matching failure. Here both StereoAnyVideo and
classical SGBM are evaluated, with every pixel binned by its local L/R photometric
discrepancy measured at the GT-correct correspondence.

Interpretation:
  * both degrade together with the discrepancy -> data-level corruption that no
    architecture fixes for free. This is the actionable case: it motivates building
    photometric invariance into the matcher.
  * only SGBM degrades -> the learned model already handles it; nothing to add.
  * neither degrades -> the violation is real but harmless; direction B is dead.

Controls, because the obvious confound is that specular/occluded pixels are both
photometrically inconsistent AND independently hard:
  * report the specular-excluded curve alongside the raw one;
  * report texture per bin, so a trend cannot be blamed on texture alone.
"""

import argparse
import json
import os
from glob import glob

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

cv2.setNumThreads(4)
SCARED_ROOT = "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared_processed"


def lr_discrepancy(img_l, img_r, disp, valid, gamma=2.2):
    """|log I_L(x) - log I_R(x-d)| at the GT correspondence, as a full map."""
    H, W = disp.shape
    def lin(im):
        return np.power(np.clip(im.astype(np.float32).mean(-1) / 255.0, 1e-4, 1.0), gamma)
    Ll, Lr = lin(img_l), lin(img_r)
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    mapx = xx - disp
    warped = cv2.remap(Lr, mapx.astype(np.float32), yy, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    ok = valid & (mapx >= 1) & (mapx < W - 1) & np.isfinite(warped)
    ok &= (Ll > 0.02 ** gamma) & (Ll < 0.95 ** gamma)
    ok &= (warped > 0.02 ** gamma) & (warped < 0.95 ** gamma)
    disc = np.full(disp.shape, np.nan, np.float32)
    disc[ok] = np.abs(np.log(Ll[ok]) - np.log(warped[ok]))
    return disc, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=int, nargs="*", default=[8, 9])
    ap.add_argument("--only_first_n", type=int, default=2)
    ap.add_argument("--sample_len", type=int, default=20)
    ap.add_argument("--resize", type=int, default=512)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--ckpt", default="./checkpoints/StereoAnyVideo_MIX.pth")
    ap.add_argument("--gamma", type=float, default=2.2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results/lr_error_link.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    from stereoanyvideo.models.stereoanyvideo_model import StereoAnyVideoModel
    from stereoanyvideo.datasets.endo_datasets import SCAREDDataset

    model = StereoAnyVideoModel(model_weights=args.ckpt)
    model.eval()
    ds = SCAREDDataset(split="test", dataset_ids=args.datasets,
                       sample_len=args.sample_len,
                       only_first_n_samples=args.only_first_n)
    sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=192, blockSize=7,
                                 P1=8 * 3 * 49, P2=32 * 3 * 49, uniquenessRatio=5,
                                 speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1)

    edges = [0.0, 0.05, 0.10, 0.20, 0.35, 0.60, 1.0, 10.0]
    nb = len(edges) - 1
    acc = {m: [{"n": 0, "abs": 0.0, "bad2": 0} for _ in range(nb)]
           for m in ("model", "sgbm", "model_nospec")}
    tex_acc = [{"n": 0, "s": 0.0} for _ in range(nb)]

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
            pm = model({"stereo_video": img}, iters=args.iters)["disparity"][:, :1].float()
        gt = s["disp"][:, 0].abs().float()
        valid = s["valid_disp"][:, 0].bool()
        if args.resize > 0:
            gt = F.interpolate(gt, pm.shape[-2:], mode="nearest") * sf
            valid = F.interpolate(valid.unsqueeze(1).float(), pm.shape[-2:],
                                  mode="nearest").squeeze(1).bool()
        k = min(pm.shape[0], gt.shape[0])
        pm, gt, valid = pm[:k].numpy()[:, 0], gt[:k].numpy()[:, 0], valid[:k].numpy()

        for t in range(k):
            l = img[t, 0].permute(1, 2, 0).numpy().astype(np.uint8)
            r = img[t, 1].permute(1, 2, 0).numpy().astype(np.uint8)
            disc, ok = lr_discrepancy(l, r, gt[t], valid[t], args.gamma)
            if ok.sum() < 1000:
                continue
            ps = sgbm.compute(l, r).astype(np.float32) / 16.0

            em = np.abs(pm[t] - gt[t])
            es = np.abs(ps - gt[t])
            okc = ok & (ps > 0)

            g = l.astype(np.float32).mean(-1) / 255.0
            mu = cv2.blur(g, (9, 9)); sq = cv2.blur(g * g, (9, 9))
            tex = np.sqrt(np.maximum(sq - mu * mu, 0))
            hsv_v = l.astype(np.float32).max(-1) / 255.0
            hsv_s = (l.max(-1) - l.min(-1)).astype(np.float32) / np.maximum(l.max(-1), 1)
            spec = (hsv_v > 0.85) & (hsv_s < 0.25)

            for b in range(nb):
                m = ok & (disc >= edges[b]) & (disc < edges[b + 1])
                if m.sum() >= 20:
                    a = acc["model"][b]
                    a["n"] += int(m.sum()); a["abs"] += float(em[m].sum())
                    a["bad2"] += int((em[m] > 2).sum())
                    tex_acc[b]["n"] += int(m.sum()); tex_acc[b]["s"] += float(tex[m].sum())
                m2 = m & ~spec
                if m2.sum() >= 20:
                    a = acc["model_nospec"][b]
                    a["n"] += int(m2.sum()); a["abs"] += float(em[m2].sum())
                    a["bad2"] += int((em[m2] > 2).sum())
                m3 = okc & (disc >= edges[b]) & (disc < edges[b + 1])
                if m3.sum() >= 20:
                    a = acc["sgbm"][b]
                    a["n"] += int(m3.sum()); a["abs"] += float(es[m3].sum())
                    a["bad2"] += int((es[m3] > 2).sum())

    print("\n  L/R photometric discrepancy |log I_L - log I_R| at the GT match")
    print("  vs stereo error. Both matchers, same pixels.\n")
    print("   |log-ratio| bin |    %px | SAV EPE | SAV bad2 | SGBM EPE | noSpec EPE | mean tex")
    print("  " + "-" * 88)
    tot = sum(a["n"] for a in acc["model"])
    rows = []
    for b in range(nb):
        a, sg, ns, tx = acc["model"][b], acc["sgbm"][b], acc["model_nospec"][b], tex_acc[b]
        if a["n"] == 0:
            continue
        row = {
            "bin": f"[{edges[b]:.2f},{edges[b+1]:.2f})",
            "pct_px": 100 * a["n"] / max(tot, 1),
            "model_epe": a["abs"] / a["n"], "model_bad2": 100 * a["bad2"] / a["n"],
            "sgbm_epe": sg["abs"] / sg["n"] if sg["n"] else float("nan"),
            "nospec_epe": ns["abs"] / ns["n"] if ns["n"] else float("nan"),
            "tex": tx["s"] / tx["n"] if tx["n"] else float("nan"),
        }
        rows.append(row)
        print(f"   {row['bin']:>14} | {row['pct_px']:5.1f}% | {row['model_epe']:7.3f} | "
              f"{row['model_bad2']:7.2f}% | {row['sgbm_epe']:8.3f} | "
              f"{row['nospec_epe']:10.3f} | {row['tex']:7.4f}")

    if len(rows) >= 2:
        lo, hi = rows[0], rows[-1]
        print(f"\n  StereoAnyVideo EPE  {lo['bin']} -> {hi['bin']} : "
              f"{lo['model_epe']:.3f} -> {hi['model_epe']:.3f}  "
              f"({hi['model_epe']/max(lo['model_epe'],1e-9):.2f}x)")
        print(f"  SGBM           EPE  : {lo['sgbm_epe']:.3f} -> {hi['sgbm_epe']:.3f}  "
              f"({hi['sgbm_epe']/max(lo['sgbm_epe'],1e-9):.2f}x)")
        print(f"  specular-excluded   : {lo['nospec_epe']:.3f} -> {hi['nospec_epe']:.3f}  "
              f"({hi['nospec_epe']/max(lo['nospec_epe'],1e-9):.2f}x)")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump({"config": vars(args), "bins": rows}, open(args.out, "w"), indent=2)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
