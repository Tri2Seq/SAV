"""Probe B-v2: is brightness constancy violated BETWEEN the stereo pair, and does
that violation predict where stereo matching fails?

Distinct from the falsified cue. B-v1 claimed brightness predicts depth (log I ~
-2 log Z) and is dead. This claims something else entirely: in a stereo endoscope
the illuminator sits at the scope tip, so the two cameras view each surface point
from different angles under fixed lighting. Specular lobes land in different image
positions, the foreshortening term (n.v) differs per view, and the light-to-surface
path length differs. Therefore I_left(x) != I_right(x - d) even for a CORRECT match.

That is a violation of the brightness-constancy assumption every correlation-based
matcher is built on, and it would corrupt the cost volume itself.

Consistency with what is already measured: StereoAnyVideo and classical SGBM fail
in the same places by the same factor (~1.1x across every disparity bin). A shared
data-level corruption explains that; a model deficiency does not.

Four questions, in order of increasing importance:
  Q1 How large is the L/R photometric discrepancy at GT-CORRECT matches?
  Q2 Is it systematic (predictable from geometry) or just noise?
  Q3 Does matching error concentrate where the discrepancy is large?   <-- the point
  Q4 Is it worse than a same-image control, i.e. not merely sensor noise?

Q3 is what would make this actionable: it links the phenomenon to the failure.
"""

import argparse
import json
import os
from glob import glob

import cv2
import numpy as np

cv2.setNumThreads(4)
SCARED_ROOT = "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared_processed"


def sample_matched(img_l, img_r, disp, valid, gamma=2.2, max_pts=40000):
    """Sample GT-corresponding pixel pairs and return per-pair measurements."""
    H, W = disp.shape
    ys, xs = np.nonzero(valid)
    if ys.size == 0:
        return None
    if ys.size > max_pts:
        k = np.random.choice(ys.size, max_pts, replace=False)
        ys, xs = ys[k], xs[k]
    d = disp[ys, xs]
    xr = xs - d
    ok = (xr >= 1) & (xr < W - 1)
    ys, xs, xr, d = ys[ok], xs[ok], xr[ok], d[ok]
    if ys.size < 500:
        return None

    def lin(img):
        return np.power(np.clip(img.astype(np.float32).mean(-1) / 255.0, 1e-4, 1.0), gamma)

    Ll, Lr = lin(img_l), lin(img_r)
    il = Ll[ys, xs]
    # bilinear sample of the right image at the sub-pixel match
    x0 = np.floor(xr).astype(int)
    fx = xr - x0
    ir = Lr[ys, x0] * (1 - fx) + Lr[ys, np.minimum(x0 + 1, W - 1)] * fx

    good = (il > 0.02 ** gamma) & (ir > 0.02 ** gamma) & \
           (il < 0.95 ** gamma) & (ir < 0.95 ** gamma)
    if good.sum() < 500:
        return None
    return {
        "y": ys[good], "x": xs[good], "d": d[good],
        "il": il[good], "ir": ir[good],
        "logratio": np.log(il[good]) - np.log(ir[good]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=int, nargs="*", default=[8, 9])
    ap.add_argument("--frames_per_kf", type=int, default=4)
    ap.add_argument("--gamma", type=float, default=2.2)
    ap.add_argument("--model_json", default="",
                    help="optional: per-pixel error map dir for Q3 (unused if empty)")
    ap.add_argument("--out", default="results/lr_photometric.json")
    args = ap.parse_args()

    allr, alld, allx, allsat = [], [], [], []
    ctrl = []
    nf = 0

    for ds in args.datasets:
        for kf in sorted(glob(os.path.join(SCARED_ROOT, f"dataset_{ds}", "keyframe_*"))):
            cp = os.path.join(kf, "stereo_calib.json")
            if not os.path.exists(cp):
                continue
            scale = -float(json.load(open(cp))["P2"]["data"][3])
            lefts = sorted(glob(os.path.join(kf, "data/left_rectified/*.png")))
            rights = sorted(glob(os.path.join(kf, "data/right_rectified/*.png")))
            disps = sorted(glob(os.path.join(kf, "data/disparity/*.png")))
            n = min(len(lefts), len(rights), len(disps))
            if n == 0:
                continue
            for i in np.linspace(0, n - 1, args.frames_per_kf).astype(int):
                il_img = cv2.imread(lefts[i]); ir_img = cv2.imread(rights[i])
                dr = cv2.imread(disps[i], cv2.IMREAD_UNCHANGED)
                if il_img is None or ir_img is None or dr is None:
                    continue
                disp = dr.astype(np.float32) / 128.0
                valid = disp > 0
                if valid.mean() < 0.05:
                    continue
                s = sample_matched(il_img, ir_img, disp, valid, args.gamma)
                if s is None:
                    continue
                nf += 1
                allr.append(s["logratio"])
                alld.append(s["d"])
                allx.append(s["x"] / disp.shape[1])
                allsat.append(np.maximum(s["il"], s["ir"]))

                # CONTROL: same measurement but pairing left with a WRONG match
                # (shifted 8 px). If the true-match spread is not much tighter than
                # this, the discrepancy carries no matching information.
                s2 = sample_matched(il_img, ir_img, disp + 8.0, valid, args.gamma)
                if s2 is not None:
                    ctrl.append(s2["logratio"])

    if not allr:
        print("no data")
        return
    r = np.concatenate(allr)
    d = np.concatenate(alld)
    x = np.concatenate(allx)
    sat = np.concatenate(allsat)
    c = np.concatenate(ctrl) if ctrl else np.array([])

    print(f"\n{nf} frames, {r.size} GT-matched pixel pairs\n")
    print("Q1  How big is the L/R photometric discrepancy at CORRECT matches?")
    print(f"      log-ratio  mean {r.mean():+.4f}   std {r.std():.4f}")
    pct = np.percentile(np.abs(r), [50, 75, 90, 95, 99])
    print(f"      |log-ratio| percentiles  p50 {pct[0]:.3f}  p75 {pct[1]:.3f}  "
          f"p90 {pct[2]:.3f}  p95 {pct[3]:.3f}  p99 {pct[4]:.3f}")
    ratio_pct = (np.exp(pct) - 1) * 100
    print(f"      as brightness difference: p50 {ratio_pct[0]:.1f}%  "
          f"p90 {ratio_pct[2]:.1f}%  p99 {ratio_pct[4]:.1f}%")

    if c.size:
        print(f"\nQ4  Control (deliberately WRONG match, +8px):")
        print(f"      correct-match |log-ratio| mean {np.abs(r).mean():.4f}")
        print(f"      wrong-match   |log-ratio| mean {np.abs(c).mean():.4f}")
        sep = np.abs(c).mean() / max(np.abs(r).mean(), 1e-9)
        print(f"      separation ratio {sep:.3f}x  "
              f"({'photometry is informative' if sep > 1.25 else 'WEAK: photometry barely distinguishes right from wrong'})")

    print(f"\nQ2  Is the discrepancy systematic?")
    for name, v in (("disparity", d), ("image x", x), ("max brightness", sat)):
        k = np.isfinite(v) & np.isfinite(r)
        cc = np.corrcoef(v[k], r[k])[0, 1]
        ca = np.corrcoef(v[k], np.abs(r[k]))[0, 1]
        print(f"      vs {name:16s} corr(signed) {cc:+.4f}   corr(|.|) {ca:+.4f}")

    # How much of the variance is a per-frame global gain (trivially fixable)
    # versus spatially varying (needs a real mechanism)?
    gm = []
    for arr in allr:
        gm.append(arr - arr.mean())
    resid = np.concatenate(gm)
    print(f"\n      total std {r.std():.4f} -> after removing per-frame global gain "
          f"{resid.std():.4f}")
    print(f"      => {100*(1-resid.var()/r.var()):.1f}% of variance is a global "
          f"per-frame gain, {100*resid.var()/r.var():.1f}% is spatially varying")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump({
        "n_frames": nf, "n_pairs": int(r.size),
        "logratio_mean": float(r.mean()), "logratio_std": float(r.std()),
        "abs_pct": {k: float(v) for k, v in zip([50, 75, 90, 95, 99], pct)},
        "ctrl_abs_mean": float(np.abs(c).mean()) if c.size else None,
        "true_abs_mean": float(np.abs(r).mean()),
        "resid_std_after_global_gain": float(resid.std()),
    }, open(args.out, "w"), indent=2)
    np.savez_compressed(args.out.replace(".json", "_raw.npz"),
                        logratio=r.astype(np.float16), disp=d.astype(np.float16),
                        x=x.astype(np.float16))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
