"""Second, fairer falsification probe: the DIFFERENTIAL illumination cue.

The global fit in probe_illumination.py is confounded by albedo varying across the
whole image. The mechanism actually proposed is local:

    grad(log I) = grad(log rho) + grad(log(n.v)) - 2 * grad(log Z)

In a locally uniform-albedo patch grad(log rho) ~= 0, so the intensity gradient
should track the depth gradient with slope -2. That is a strictly weaker and more
defensible claim than the global one, and it is the regime the cue would be used in.

Also corrected here: sRGB gamma. If images are gamma-encoded, an observed slope is
compressed by 1/gamma, so -2 would appear as about -0.9. We linearise first.

Controls, so a positive result cannot be an artifact:
  * shuffled  -- pair each patch's intensity gradient with ANOTHER patch's depth
                 gradient. Any apparent correlation here is a bug or a bias.
  * texture stratification -- the cue must be usable where texture is LOW, since
                 that is where stereo correlation is weak. A cue that only works in
                 textured regions is redundant with what stereo already does well.
"""

import argparse
import json
import os
from glob import glob

import cv2
import numpy as np

cv2.setNumThreads(4)
SCARED_ROOT = "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/scared_processed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=int, nargs="*", default=[8, 9, 1, 2])
    ap.add_argument("--frames_per_kf", type=int, default=3)
    ap.add_argument("--gamma", type=float, default=2.2)
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--out", default="results/illum_probe_local.json")
    args = ap.parse_args()

    # accumulate gradient pairs, stratified by local texture quartile
    buckets = {q: {"gi": [], "gz": []} for q in range(4)}
    shuffled = {"gi": [], "gz": []}
    nframes = 0

    for ds in args.datasets:
        for kf in sorted(glob(os.path.join(SCARED_ROOT, f"dataset_{ds}", "keyframe_*"))):
            cp = os.path.join(kf, "stereo_calib.json")
            if not os.path.exists(cp):
                continue
            calib = json.load(open(cp))
            scale = -float(calib["P2"]["data"][3])
            lefts = sorted(glob(os.path.join(kf, "data/left_rectified/*.png")))
            disps = sorted(glob(os.path.join(kf, "data/disparity/*.png")))
            if not lefts:
                continue
            for i in np.linspace(0, min(len(lefts), len(disps)) - 1,
                                 args.frames_per_kf).astype(int):
                img = cv2.imread(lefts[i], cv2.IMREAD_COLOR)
                d = cv2.imread(disps[i], cv2.IMREAD_UNCHANGED)
                if img is None or d is None:
                    continue
                d = d.astype(np.float32) / 128.0
                valid = d > 0
                if valid.mean() < 0.05:
                    continue
                nframes += 1
                Z = scale / np.maximum(d, 1e-6)

                I = img.astype(np.float32).mean(-1) / 255.0
                I = np.power(np.clip(I, 1e-4, 1.0), args.gamma)   # linearise
                logI = np.log(I)
                logZ = np.log(np.maximum(Z, 1e-6))

                giy, gix = np.gradient(logI)
                gzy, gzx = np.gradient(logZ)

                # texture proxy = local std of logI
                mu = cv2.blur(logI, (9, 9))
                sq = cv2.blur(logI * logI, (9, 9))
                tex = np.sqrt(np.maximum(sq - mu * mu, 0))

                # erode validity so gradients never straddle a GT hole
                vm = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                vm &= (I > 0.02 ** args.gamma) & (I < 0.95 ** args.gamma)
                if vm.sum() < 5000:
                    continue
                qs = np.percentile(tex[vm], [25, 50, 75])

                for q, (lo, hi) in enumerate([(-1, qs[0]), (qs[0], qs[1]),
                                              (qs[1], qs[2]), (qs[2], 1e9)]):
                    m = vm & (tex >= lo) & (tex < hi)
                    if m.sum() < 500:
                        continue
                    sel = np.random.choice(np.flatnonzero(m.ravel()),
                                           min(4000, m.sum()), replace=False)
                    buckets[q]["gi"].append(gix.ravel()[sel])
                    buckets[q]["gz"].append(gzx.ravel()[sel])

                sel = np.random.choice(np.flatnonzero(vm.ravel()),
                                       min(4000, vm.sum()), replace=False)
                shuffled["gi"].append(gix.ravel()[sel])
                shuffled["gz"].append(np.random.permutation(gzx.ravel()[sel]))

    def fit(gi, gz):
        gi = np.concatenate(gi); gz = np.concatenate(gz)
        k = np.isfinite(gi) & np.isfinite(gz)
        gi, gz = gi[k], gz[k]
        if gi.size < 1000:
            return np.nan, np.nan, 0
        A = np.stack([gz, np.ones_like(gz)], 1)
        slope = np.linalg.lstsq(A, gi, rcond=None)[0][0]
        return float(slope), float(np.corrcoef(gz, gi)[0, 1]), int(gi.size)

    print(f"\n{nframes} frames, gamma={args.gamma}")
    print("\n  Prediction: grad(log I) = -2 * grad(log Z) in uniform-albedo regions")
    print("  texture quartile        slope (want ~ -2)    Pearson r        n")
    print("  " + "-" * 64)
    labs = ["Q1 (flattest)", "Q2", "Q3", "Q4 (most textured)"]
    out = {}
    for q in range(4):
        if not buckets[q]["gi"]:
            continue
        s, r, n = fit(buckets[q]["gi"], buckets[q]["gz"])
        out[labs[q]] = {"slope": s, "r": r, "n": n}
        print(f"  {labs[q]:22s} {s:+8.3f}          {r:+.4f}   {n:>8}")
    s, r, n = fit(shuffled["gi"], shuffled["gz"])
    out["shuffled_control"] = {"slope": s, "r": r, "n": n}
    print(f"  {'SHUFFLED (control)':22s} {s:+8.3f}          {r:+.4f}   {n:>8}")
    print("\n  Verdict: the cue is usable only if Q1/Q2 show a clear negative slope")
    print("  well separated from the shuffled control.")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
