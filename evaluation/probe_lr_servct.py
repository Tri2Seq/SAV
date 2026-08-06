"""Independent-GT control for probe B-v2.

Threat to validity on SCARED: its GT is structured-light data warped by kinematics.
Where that GT is WRONG, the "GT correspondence" is not a true correspondence, so
brightness would differ AND measured EPE would be high -- manufacturing the exact
trend we observed, with no causal role for photometry at all.

SERV-CT removes the confound: its disparity is derived from a registered CT scan,
so it is produced independently of image intensities. It also ships explicit
occlusion masks, letting us drop non-overlap and occluded pixels outright.

If the discrepancy-vs-error trend reproduces here, GT error cannot explain it.
"""

import argparse
import json
import os
from glob import glob

import cv2
import numpy as np
import torch
import torch.nn.functional as F

cv2.setNumThreads(4)
SERV = "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/SERV-ALL"
DISP_SCALE = 256.0   # documented: pixel disparity scaled by 256, 16-bit PNG


def load_pair(exp, idx, ref="Ground_truth_CT"):
    L = cv2.imread(f"{SERV}/{exp}/Left_rectified/{idx}.png")
    R = cv2.imread(f"{SERV}/{exp}/Right_rectified/{idx}.png")
    d = cv2.imread(f"{SERV}/{exp}/{ref}/Disparity/{idx}.png", cv2.IMREAD_UNCHANGED)
    occ = cv2.imread(f"{SERV}/{exp}/{ref}/OcclusionL/{idx}.png")
    cal = f"{SERV}/{exp}/Rectified_calibration/{idx}.json"
    if L is None or R is None or d is None or not os.path.exists(cal):
        return None
    disp = d.astype(np.float32) / DISP_SCALE
    valid = disp > 0
    if occ is not None:
        # The labels replace pixels in an RGB image; unlabelled pixels retain
        # their original colour. OpenCV loads blue, green, red channel order.
        blue, green, red = cv2.split(occ)
        invalid = (
            ((red > 240) & (green < 20) & (blue < 20))
            | ((blue > 240) & (green < 20) & (red < 20))
            | ((red > 240) & (green > 240) & (blue < 20))
        )
        valid &= ~invalid
    return L, R, disp, valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="./checkpoints/StereoAnyVideo_MIX.pth")
    ap.add_argument("--gamma", type=float, default=2.2)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results/lr_servct.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    from stereoanyvideo.models.stereoanyvideo_model import StereoAnyVideoModel
    model = StereoAnyVideoModel(model_weights=args.ckpt)
    model.eval()
    sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=192, blockSize=7,
                                 P1=8 * 3 * 49, P2=32 * 3 * 49, uniquenessRatio=5,
                                 speckleWindowSize=100, speckleRange=2, disp12MaxDiff=1)

    items = []
    for exp in ("Experiment_1", "Experiment_2"):
        for p in sorted(glob(f"{SERV}/{exp}/Left_rectified/*.png")):
            items.append((exp, os.path.basename(p)[:-4]))
    print(f"SERV-CT: {len(items)} image pairs")

    edges = [0.0, 0.05, 0.10, 0.20, 0.35, 0.60, 1.0, 10.0]
    nb = len(edges) - 1
    acc = {m: [{"n": 0, "abs": 0.0, "bad2": 0} for _ in range(nb)]
           for m in ("model", "sgbm")}
    tex_acc = [{"n": 0, "s": 0.0} for _ in range(nb)]
    overall_rows = []

    for exp, idx in items:
        got = load_pair(exp, idx)
        if got is None:
            continue
        L, R, disp, valid = got
        if valid.sum() < 2000:
            continue
        H, W = disp.shape

        # StereoAnyVideo needs a temporal axis; a static pair is repeated.
        vid = torch.stack([
            torch.from_numpy(cv2.cvtColor(L, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float(),
            torch.from_numpy(cv2.cvtColor(R, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float(),
        ])[None].repeat(12, 1, 1, 1, 1)
        with torch.no_grad():
            pm = model({"stereo_video": vid}, iters=args.iters)["disparity"][:, :1].float()
        pred = pm[0, 0].numpy() if pm.shape[0] else None
        if pred is None or pred.shape != disp.shape:
            pred = cv2.resize(pm[0, 0].numpy(), (W, H))
        ps = sgbm.compute(L, R).astype(np.float32) / 16.0

        def lin(im):
            return np.power(np.clip(im.astype(np.float32).mean(-1) / 255.0, 1e-4, 1.0),
                            args.gamma)
        Ll, Lr = lin(L), lin(R)
        xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        mapx = (xx - disp).astype(np.float32)
        warped = cv2.remap(Lr, mapx, yy, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        ok = valid & (mapx >= 1) & (mapx < W - 1) & np.isfinite(warped)
        ok &= (Ll > 0.02 ** args.gamma) & (Ll < 0.95 ** args.gamma)
        ok &= (warped > 0.02 ** args.gamma) & (warped < 0.95 ** args.gamma)
        if ok.sum() < 1000:
            continue
        disc = np.full(disp.shape, np.nan, np.float32)
        disc[ok] = np.abs(np.log(Ll[ok]) - np.log(warped[ok]))

        g = L.astype(np.float32).mean(-1) / 255.0
        mu = cv2.blur(g, (9, 9)); sq = cv2.blur(g * g, (9, 9))
        tex = np.sqrt(np.maximum(sq - mu * mu, 0))

        em = np.abs(pred - disp)
        es = np.abs(ps - disp)
        metric_valid = valid & np.isfinite(pred)
        metric_error = em[metric_valid]
        overall_rows.append({
            "experiment": exp,
            "index": idx,
            "valid_pixels": int(metric_error.size),
            "epe": float(metric_error.mean()),
            "rmse": float(np.sqrt(np.mean(metric_error ** 2))),
            "bad1": float((metric_error > 1).mean() * 100),
            "bad2": float((metric_error > 2).mean() * 100),
            "bad3": float((metric_error > 3).mean() * 100),
        })
        for b in range(nb):
            m = ok & (disc >= edges[b]) & (disc < edges[b + 1])
            if m.sum() >= 20:
                a = acc["model"][b]
                a["n"] += int(m.sum()); a["abs"] += float(em[m].sum())
                a["bad2"] += int((em[m] > 2).sum())
                tex_acc[b]["n"] += int(m.sum()); tex_acc[b]["s"] += float(tex[m].sum())
            m2 = m & (ps > 0)
            if m2.sum() >= 20:
                a = acc["sgbm"][b]
                a["n"] += int(m2.sum()); a["abs"] += float(es[m2].sum())
                a["bad2"] += int((es[m2] > 2).sum())

    print("\n  SERV-CT (CT-derived GT, independent of photometry; occlusions removed)\n")
    print("   |log-ratio| bin |    %px | SAV EPE | SAV bad2 | SGBM EPE | mean tex")
    print("  " + "-" * 74)
    tot = sum(a["n"] for a in acc["model"])
    rows = []
    for b in range(nb):
        a, sg, tx = acc["model"][b], acc["sgbm"][b], tex_acc[b]
        if a["n"] == 0:
            continue
        row = {"bin": f"[{edges[b]:.2f},{edges[b+1]:.2f})",
               "pct_px": 100 * a["n"] / max(tot, 1),
               "model_epe": a["abs"] / a["n"], "model_bad2": 100 * a["bad2"] / a["n"],
               "sgbm_epe": sg["abs"] / sg["n"] if sg["n"] else float("nan"),
               "tex": tx["s"] / tx["n"] if tx["n"] else float("nan")}
        rows.append(row)
        print(f"   {row['bin']:>14} | {row['pct_px']:5.1f}% | {row['model_epe']:7.3f} | "
              f"{row['model_bad2']:7.2f}% | {row['sgbm_epe']:8.3f} | {row['tex']:7.4f}")
    if len(rows) >= 2:
        lo, hi = rows[0], rows[-1]
        print(f"\n  SAV  EPE {lo['model_epe']:.3f} -> {hi['model_epe']:.3f} "
              f"({hi['model_epe']/max(lo['model_epe'],1e-9):.2f}x)")
        print(f"  SGBM EPE {lo['sgbm_epe']:.3f} -> {hi['sgbm_epe']:.3f} "
              f"({hi['sgbm_epe']/max(lo['sgbm_epe'],1e-9):.2f}x)")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    overall = {
        key: float(np.mean([row[key] for row in overall_rows]))
        for key in ("epe", "rmse", "bad1", "bad2", "bad3")
    }
    json.dump(
        {"overall_pair_macro": overall, "per_pair": overall_rows, "bins": rows},
        open(args.out, "w"),
        indent=2,
    )
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
