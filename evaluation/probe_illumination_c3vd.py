"""Third illumination probe, on C3VD -- the most favourable possible test.

C3VD is a phantom colon filmed with a real colonoscope, and it ships GT depth AND
GT surface normals, so the foreshortening term needs no estimation. A colonoscope's
light really is tip-mounted and co-located with the sensor. If the 1/Z^2 shading cue
is recoverable anywhere, it is here.

This separates two very different conclusions:
  * fails on SCARED but works here -> SCARED's da Vinci pipeline (auto-gain, tone
    mapping) destroys the cue; the physics is fine.
  * fails here too -> the cue is not usable for endoscopic stereo, full stop.
"""

import argparse
import json
import os
from glob import glob

import cv2
import numpy as np

cv2.setNumThreads(4)
C3VD = "/home/ubuntu/zhixingyuan/develop/sjx/Graduate/data/C3VD/Registered_Videos/C3VD"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="*", default=None)
    ap.add_argument("--frames_per_seq", type=int, default=6)
    ap.add_argument("--gamma", type=float, default=2.2)
    ap.add_argument("--out", default="results/illum_probe_c3vd.json")
    args = ap.parse_args()

    seqs = args.seqs or sorted(os.listdir(C3VD))[:8]
    glob_gi, glob_gz = [], []
    shuf_gi, shuf_gz = [], []
    pooled = {"logI": [], "logZ": []}
    nf = 0
    skips = {}

    for sq in seqs:
        d = os.path.join(C3VD, sq)
        if not os.path.isdir(d):
            continue
        depths = sorted(glob(os.path.join(d, "*_depth.tiff")))
        if not depths:
            continue
        for dp in [depths[i] for i in
                   np.linspace(0, len(depths) - 1, args.frames_per_seq).astype(int)]:
            stem = os.path.basename(dp).split("_")[0]
            cp = os.path.join(d, f"{int(stem)}_color.png")
            npth = os.path.join(d, f"{stem}_normals.tiff")
            if not (os.path.exists(cp) and os.path.exists(npth)):
                skips["missing"] = skips.get("missing", 0) + 1
                continue
            Z = cv2.imread(dp, cv2.IMREAD_UNCHANGED)
            img = cv2.imread(cp, cv2.IMREAD_COLOR)
            nrm = cv2.imread(npth, cv2.IMREAD_UNCHANGED)
            if Z is None or img is None or nrm is None:
                skips["unreadable"] = skips.get("unreadable", 0) + 1
                continue
            Z = Z.astype(np.float32)
            if Z.max() > 1000:            # 16-bit encoded depth
                Z = Z / 65535.0 * 100.0   # -> mm scale (monotone; slope is scale-free)
            if img.shape[:2] != Z.shape[:2]:
                img = cv2.resize(img, (Z.shape[1], Z.shape[0]))
            if nrm.shape[:2] != Z.shape[:2]:
                nrm = cv2.resize(nrm, (Z.shape[1], Z.shape[0]))
            nf += 1

            I = img.astype(np.float32).mean(-1) / 255.0
            I = np.power(np.clip(I, 1e-4, 1.0), args.gamma)
            logI, logZ = np.log(I), np.log(np.maximum(Z, 1e-6))

            n = nrm.astype(np.float32)
            if n.ndim == 3 and n.shape[2] >= 3:
                n = n[..., :3]
                # C3VD normals are uint16-encoded into [-1, 1]
                if n.max() > 300:
                    n = n / 32767.5 - 1.0
                elif n.max() > 1.5:
                    n = n / 127.5 - 1.0
                n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
                ndotv = np.clip(np.abs(n[..., 2]), 1e-3, 1.0)
            else:
                ndotv = np.ones_like(Z)

            ok = (Z > 1e-3) & np.isfinite(Z) & (I > 0.02 ** args.gamma) & (I < 0.95 ** args.gamma)
            ok &= cv2.erode(ok.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            if ok.sum() < 5000:
                skips["few_valid"] = skips.get("few_valid", 0) + 1
                continue

            corr = logI - np.log(ndotv)
            pooled["logZ"].append(logZ[ok][::7])
            pooled["logI"].append(corr[ok][::7])

            _, gix = np.gradient(corr)
            _, gzx = np.gradient(logZ)
            sel = np.random.choice(np.flatnonzero(ok.ravel()),
                                   min(6000, ok.sum()), replace=False)
            glob_gi.append(gix.ravel()[sel]); glob_gz.append(gzx.ravel()[sel])
            shuf_gi.append(gix.ravel()[sel])
            shuf_gz.append(np.random.permutation(gzx.ravel()[sel]))

    def fit(a, b):
        a = np.concatenate(a); b = np.concatenate(b)
        k = np.isfinite(a) & np.isfinite(b)
        a, b = a[k], b[k]
        A = np.stack([b, np.ones_like(b)], 1)
        s = np.linalg.lstsq(A, a, rcond=None)[0][0]
        return float(s), float(np.corrcoef(b, a)[0, 1]), int(a.size)

    print(f"\nC3VD: {nf} frames from {len(seqs)} sequences, gamma={args.gamma}")
    print(f"  skips: {skips}")
    gs, gr, gn = fit(pooled["logI"], pooled["logZ"])
    print(f"\n  GLOBAL  log I - log(n.v) vs log Z : slope {gs:+.3f}  r {gr:+.4f}  n {gn}")
    ds, dr, dn = fit(glob_gi, glob_gz)
    ss, sr, sn = fit(shuf_gi, shuf_gz)
    print(f"  LOCAL   grad version             : slope {ds:+.3f}  r {dr:+.4f}  n {dn}")
    print(f"  LOCAL   shuffled control         : slope {ss:+.3f}  r {sr:+.4f}  n {sn}")
    print("\n  (want slope ~ -2 and |r| clearly above the shuffled control)")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump({"global": {"slope": gs, "r": gr},
               "local": {"slope": ds, "r": dr},
               "shuffled": {"slope": ss, "r": sr}}, open(args.out, "w"), indent=2)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
