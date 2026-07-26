"""Falsification probe for the illumination-physics prior.

Claim under test: in endoscopy the light source is co-located with the camera, so
observed intensity follows I ~= rho * (n.v) / Z^2. Taking logs, log I should fall
off with log Z at a slope near -2, with albedo rho and the foreshortening term
(n.v) as nuisance factors.

If that slope is not recoverable from real SCARED frames using GT depth, then a
shading-based depth cue cannot help and direction B is dead. Measured here before
any model is built.

Three progressively stricter tests:
  1. raw          log I vs log Z, no correction         (nuisance-dominated)
  2. +normals     log I - log(n.v) vs log Z             (removes foreshortening)
  3. +normals, flat-albedo pixels only                  (removes albedo variation)

Test 3 is the one that matters: it is exactly the textureless regime where stereo
correlation is weakest, so a usable slope there is what makes the cue complementary.
"""

import argparse
import json
import os
from glob import glob

import cv2
import numpy as np

cv2.setNumThreads(4)

SCARED_ROOT = "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared_processed"


def normals_from_depth(Z, fx, fy):
    """Surface normals in camera frame from a depth map (mm)."""
    zy, zx = np.gradient(Z)
    # dZ/dx in metric units: pixel spacing at depth Z is Z/fx
    nx = -zx * fx / np.maximum(Z, 1e-6)
    ny = -zy * fy / np.maximum(Z, 1e-6)
    nz = np.ones_like(Z)
    n = np.stack([nx, ny, nz], -1)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    return n


def view_dirs(H, W, fx, fy, cx, cy):
    xx, yy = np.meshgrid(np.arange(W), np.arange(H))
    v = np.stack([(xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx, float)], -1)
    v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)
    return v


def robust_slope(x, y):
    """Least-squares slope with 2-sigma trimming, plus Pearson r."""
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if x.size < 500:
        return np.nan, np.nan, 0
    for _ in range(3):
        A = np.stack([x, np.ones_like(x)], 1)
        sol = np.linalg.lstsq(A, y, rcond=None)[0]
        r = y - (A @ sol)
        s = r.std()
        m = np.abs(r) < 2 * s
        if m.sum() < 500:
            break
        x, y = x[m], y[m]
    A = np.stack([x, np.ones_like(x)], 1)
    slope, _ = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(slope), float(np.corrcoef(x, y)[0, 1]), int(x.size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=int, nargs="*", default=[8, 9, 1, 2])
    ap.add_argument("--frames_per_kf", type=int, default=3)
    ap.add_argument("--flat_pct", type=float, default=25.0,
                    help="percentile of local texture below which a pixel counts as flat-albedo")
    ap.add_argument("--out", default="results/illum_probe.json")
    args = ap.parse_args()

    rows = []
    for ds in args.datasets:
        for kf in sorted(glob(os.path.join(SCARED_ROOT, f"dataset_{ds}", "keyframe_*"))):
            calib_p = os.path.join(kf, "stereo_calib.json")
            if not os.path.exists(calib_p):
                continue
            calib = json.load(open(calib_p))
            P1 = np.array(calib["P1"]["data"], float).reshape(3, 4)
            fx, fy, cx, cy = P1[0, 0], P1[1, 1], P1[0, 2], P1[1, 2]
            scale = -float(calib["P2"]["data"][3])   # fx * baseline

            lefts = sorted(glob(os.path.join(kf, "data/left_rectified/*.png")))
            disps = sorted(glob(os.path.join(kf, "data/disparity/*.png")))
            if not lefts:
                continue
            idxs = np.linspace(0, min(len(lefts), len(disps)) - 1,
                               args.frames_per_kf).astype(int)
            for i in idxs:
                img = cv2.imread(lefts[i], cv2.IMREAD_COLOR)
                d = cv2.imread(disps[i], cv2.IMREAD_UNCHANGED)
                if img is None or d is None:
                    continue
                d = d.astype(np.float32) / 128.0
                valid = d > 0
                if valid.mean() < 0.05:
                    continue
                Z = np.where(valid, scale / np.maximum(d, 1e-6), np.nan)

                # Luminance, ignoring saturated (specular) and near-black pixels
                I = img.astype(np.float32).mean(-1) / 255.0
                ok = valid & (I > 0.02) & (I < 0.95) & np.isfinite(Z)

                n = normals_from_depth(np.nan_to_num(Z, nan=np.nanmedian(Z)), fx, fy)
                v = view_dirs(*Z.shape, fx, fy, cx, cy)
                ndotv = np.clip((n * v).sum(-1), 1e-3, 1.0)

                # Local albedo variation proxy: std of log I over 9x9
                logI = np.log(np.maximum(I, 1e-4))
                mu = cv2.blur(logI, (9, 9))
                sq = cv2.blur(logI * logI, (9, 9))
                tex = np.sqrt(np.maximum(sq - mu * mu, 0))
                thr = np.percentile(tex[ok], args.flat_pct) if ok.sum() > 1000 else 0
                flat = ok & (tex < thr)

                logZ = np.log(np.maximum(Z, 1e-6))
                s1, r1, n1 = robust_slope(logZ[ok], logI[ok])
                corr = logI - np.log(ndotv)
                s2, r2, n2 = robust_slope(logZ[ok], corr[ok])
                s3, r3, n3 = robust_slope(logZ[flat], corr[flat])
                rows.append({
                    "kf": f"d{ds}_{os.path.basename(kf)}", "frame": int(i),
                    "raw_slope": s1, "raw_r": r1,
                    "nrm_slope": s2, "nrm_r": r2,
                    "flat_slope": s3, "flat_r": r3, "n_flat": n3,
                    "Zmed": float(np.nanmedian(Z)),
                })

    if not rows:
        print("no data")
        return
    def agg(k):
        v = np.array([r[k] for r in rows if np.isfinite(r[k])])
        return v.mean(), v.std(), np.median(v)

    print(f"\n{len(rows)} frames from {len(set(r['kf'] for r in rows))} keyframes")
    print(f"median scene depth {np.median([r['Zmed'] for r in rows]):.1f} mm\n")
    print("  test                                     slope (want ~ -2)      Pearson r")
    print("  " + "-" * 68)
    for key, lab in (("raw", "1. log I  vs log Z"),
                     ("nrm", "2. log I - log(n.v)  vs log Z"),
                     ("flat", "3. same, flat-albedo pixels only")):
        m, s, md = agg(f"{key}_slope")
        rm, rs, rmd = agg(f"{key}_r")
        print(f"  {lab:40s} {m:+6.2f} +/- {s:4.2f} (med {md:+5.2f})   {rm:+.3f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(rows, open(args.out, "w"), indent=2)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
