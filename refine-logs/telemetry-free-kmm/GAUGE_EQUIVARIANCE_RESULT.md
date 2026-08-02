# Predictor-Coherent Gauge Equivariance

## Mechanism

Let a physical anchor point and anchor-to-current motion be `(X,R,t)`. Suppose
the stereo predictor's lifted geometry carries a uniform scale perturbation

\[
\widehat X=sX,\qquad s>0.
\]

PnP on that same geometry is scale equivariant: if `(R,t)` explains current
image coordinates for `X`, then `(R,st)` explains the same coordinates for
`sX`, because

\[
\pi(R\widehat X+st)
=\pi(s(RX+t))
=\pi(RX+t).
\]

Thus the self-motion translation and the anchor geometry share one predictor
gauge. An externally supplied physical translation does not share this
equivariance:

\[
\pi(RsX+t)\ne\pi(RX+t)
\]

in general. The automatic pose can therefore transport a biased predicted
surface more coherently than an independently measured physical pose, even
when the latter is more accurate as a camera-motion measurement.

This does not make an incorrect stereo depth physically correct. It states that
the *transport operator* commutes with a common geometry/motion scale, so the
anchor's spatial estimate is moved to the correct image location without
requiring its prediction error to match the robot coordinate gauge.

## Controlled Scale Perturbation

On all 19 non-anchor pairs of d6k1, multiply the frozen anchor disparity by
`a in {0.5,0.8,1.0,1.2,1.5,2.0}`. This scales lifted geometry by `s=1/a`.
Rerun the unchanged SIFT/PnP estimator.

| Disparity multiplier `a` | Expected translation ratio `1/a` | Observed median ratio | Maximum rotation change | Maximum median-reprojection change |
|---:|---:|---:|---:|---:|
| 0.5 | 2.0000 | 2.0000 | 2.5e-8 deg | 0.0000 px |
| 0.8 | 1.2500 | 1.2500 | 0.0066 deg | 0.0019 px |
| 1.0 | 1.0000 | 1.0000 | 0.0000 deg | 0.0000 px |
| 1.2 | 0.8333 | 0.8333 | 0.0370 deg | 0.0041 px |
| 1.5 | 0.6667 | 0.6667 | 0.0113 deg | 0.0057 px |
| 2.0 | 0.5000 | 0.5000 | 4.0e-8 deg | 0.0000 px |

The translation co-scales essentially exactly while image reprojection remains
invariant. This is a positive causal mechanism test, not a correlation.

The endpoint perturbations `a=0.5,1,2` were then repeated over all 76
non-anchor pairs in d6k1--d6k4. All pose solves remained valid and the observed
translation ratios followed the same exact `1/a` law; the intermediate six-point
sweep above is retained for the detailed table.

## Link to the Dataset6 System Result

Across all dataset6 non-anchor frames, automatic PnP has median translation
scale ratio 0.823 relative to the robot pose, median rotation error 0.887
degrees, and median translation-direction cosine 0.997. Despite that physical
scale difference, it closes 92--109% of the robot-pose KMM downstream gaps and
slightly exceeds the robot control in macro DTCE.

The scale-equivariance experiment explains how these facts can coexist: the
automatic translation is coupled to the predicted anchor geometry used by the
renderer. TF-MM should therefore be evaluated by both pose accuracy and
downstream transport accuracy; treating robot-pose closeness as the sole target
would optimize the wrong gauge for a biased learned surface.

## Required Reviewer Controls

1. Repeat the exact scale perturbation on every dataset6 clip and selected
   training clips; the expected inverse slope must hold.
2. Compare automatic versus robot-pose reprojection under the same disparity
   perturbations.
3. Separate uniform scale from non-uniform shape error; the proposition only
   guarantees the former.
4. Train or accelerate only estimators that explicitly consume metric anchor
   geometry, so gauge equivariance is structurally preserved.
5. Confirm the frozen mechanism once on dataset7 before any final test access.
