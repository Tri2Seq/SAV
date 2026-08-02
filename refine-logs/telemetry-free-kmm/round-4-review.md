# Round 4 Raw Review: Telemetry-Free Metric Memory

## Summary Assessment

The all-dataset6 result changes the status of this project. Telemetry removal is
no longer speculative: a deterministic estimator using only rectified video,
frozen LAS2-L anchor disparity, and fixed stereo calibration produces valid
direct poses for every evaluated non-anchor pair and retains roughly 92--109%
of the robot-pose KMM gain. The estimator does not read robot pose or ground
truth depth.

The comparison is substantially controlled. Automatic and robot-pose KMM use
the same anchor, current prediction, calibration, renderer, innovation scale,
and horizon; only the transform source changes. The two coordinate conversion
paths must nevertheless be proven numerically equivalent.

The median pose result—translation scale 0.823, direction cosine 0.997, rotation
error 0.887 degrees—shows that physically accurate translation is not required
to recover downstream memory gain. Predictor-coherent gauge is mathematically
valid under uniform anchor-depth scaling:

\[
\hat X=sX,\quad \hat t=st,\quad
\pi(R\hat X+\hat t)=\pi(s(RX+t))=\pi(RX+t).
\]

This is a stronger mechanism than "PnP replaces PoseNet." It guarantees
image-plane transport coherence, not unbiased physical depth. Robot timing or
calibration error, tissue deformation, and effective-motion fitting remain
competing explanations until controlled.

The 40.2 ms online motion measurement and 0.639 ms renderer remove the claimed
1-FPS barrier. At about 24.5 FPS for motion plus memory, neither reused-feature
PnP nor a learned student is justified. A fully integrated LAS2-S streaming
benchmark remains required.

## Scores

| Criterion | Score |
|---|---:|
| Problem Fidelity | 9/10 |
| Method Specificity | 8/10 |
| Contribution Quality | 6/10 |
| Frontier Leverage | 8/10 |
| Feasibility | 8/10 |
| Validation Focus | 6/10 |
| Venue Readiness | 6/10 |

**Weighted overall score: 7.5/10. Verdict: REVISE.**

## Problem Fidelity

The method genuinely removes framewise telemetry. The estimator consumes only
rectified left frames, frozen anchor disparity, and `P1/P2`. It does not load
robot pose, GT disparity/depth, or encoder state. Poses are direct rather than
accumulated.

Clarify the deployment contract:

> No test-time learning, depth optimization, or pose-graph optimization is
> used; a fixed real-time PnP-RANSAC/LM geometric solve is permitted.

Call the output an effective transport or prediction-gauge pose rather than
necessarily physical camera self-motion, because deforming tissue may also
affect it.

## Method Specificity

The implementation is concrete, but required surgical fixes are:

- support separate `fx,fy` or assert equality;
- derive calibration scaling from actual image/prediction sizes rather than a
  manual scalar;
- verify saved frame names;
- store calibration and all effective solver arguments in the pose artifact;
- record positive-depth fraction and spatial inlier distribution;
- report 76/76 estimated non-anchor poses plus four identity anchors.

## Contribution Quality

A mean reviewer can call the implementation standard RGB-D PnP plus z-buffered
fusion. The strongest defensible contribution is:

> Prediction-gauge-coherent motion for telemetry-free metric stereo memory:
> estimating transport from the same predicted geometry used by memory can be
> more projection-consistent than applying externally accurate physical motion
> to a biased depth predictor.

The proposition proves PnP translation scale equivariance, invariant inlier
pixels/reprojection under paired scale, and coherent projected support. It does
not prove unbiased rendered depth and extends only approximately to nonuniform
shape error, bad matches, deformation, and occlusion.

Required causal controls:

1. synthetic paired anchor-scale/PnP perturbation;
2. paired versus unpaired transport using re-estimated PnP, fixed PnP, physical
   robot pose, and scale-adjusted robot translation;
3. GT anchor geometry control;
4. correlation between PnP/robot translation ratio and LAS2/GT anchor-depth
   scale at inlier points.

If these fail, deformation fitting, calibration, or synchronization is the more
likely explanation.

## Frontier Leverage and Feasibility

Keep only LAS2-L anchor, cached SIFT/metric points, current SIFT matching/PnP,
LAS2-S fallback, and CUDA renderer. Delete the student, dual-eye pose branch,
DINO, learned gate, and solver distillation.

The incremental runtime passes its module gate, but reconcile offline wall time
with in-memory timing and run a fully integrated benchmark over at least 100
frames with preprocessing, LAS2-S, SIFT, matching, PnP, render, output update,
CPU/GPU overlap, synchronization, cold/steady timings, hardware, and memory.
Until then claim real-time only for motion plus memory.

## Validation Focus

### Kinematic reference, not oracle

Rename oracle gap to kinematic-gain retention. Under the gauge hypothesis,
physical robot motion need not be optimal for biased predicted geometry.

### Coordinate-path equivalence

Export robot-derived direct relative transforms in the same rectified convention
and feed them through `--relative_pose_file`. Outputs must match the normal
robot path to numerical tolerance. This audits direction, inversion,
rectification, units, indexing, and renderer paths.

### Calibration and ordering

Lock fixed rig metadata, focal handling, derived resizing, and identical ordering
of images, pose file, predictions, and GT.

### Historical exposure

Dataset6 is development evidence. Dataset7 may be untouched by the automatic
motion module but not by the complete historical stereo-memory system. Datasets
8--9 also have historical KMM exposure. Disclose this, avoid describing them as
pristine full-system tests, preserve them from further tuning, and seek an
independent calibrated stereo-video cohort for full confirmation.

### Gate scope

The reported result uses PnP validity and z-buffer support, not the proposed
pixelwise gate. The simplest final route may require only inlier count,
reprojection, positive depth, spatial spread, and global fallback. Do not add a
pixel gate without evidence.

Distinguish coherent joint scale perturbation, which reprojection should accept,
from incoherent translation perturbation at fixed geometry, which should be
rejected if it damages memory.

## Is the Result Controlled?

Mostly. Anchor, current prediction, renderer, innovation, calibration scale,
horizon, and evaluation are shared. Remaining confounds are coordinate path,
manual calibration scaling, ordering, gauge mismatch, deformation, development
selection, and incomplete machine-readable manifests.

## Does It Genuinely Remove Telemetry?

Yes. The estimator does not load robot pose or encoder data. It obtains scale
from frozen calibrated stereo disparity and motion from current image
correspondences. It may estimate an effective geometry-transport transform
rather than physical surgical-navigation pose.

## Is the Gauge Mechanism Theorem-Level?

It is theorem-level as an exact scale-equivariance proposition, though the
projective geometry itself is not new. Its scientific value is the system
consequence that physical external pose can be less useful than automatically
estimated pose when memory geometry comes from a biased predictor. Causal
controls must distinguish this explanation from deformation and calibration.

## Exact Remaining P0 Checklist

1. Robot-relative `.npz` coordinate-path equivalence.
2. Separate `fx,fy` and automatically derived calibration scale.
3. Frame-name validation and complete artifact manifest.
4. Correct 76/76 reporting.
5. Shared innovation-scale sweep for automatic and robot pose.
6. Kinematic-reference terminology.
7. Paired/unpaired scale perturbations.
8. GT-anchor and scale-adjusted robot controls.
9. Pose-scale versus inlier anchor-depth-scale correlation.
10. Competing deformation/calibration explanation controls.
11. Minimal global validity gate and coherent/incoherent stress tests.
12. Integrated streaming benchmark.
13. Explicit permission of fixed geometric online solve.
14. Frozen confirmation with disclosure of historical split exposure.

## Single Strongest Contribution

> Prediction-gauge-coherent automatic motion allows calibrated stereo memory to
> remove framewise robot telemetry while retaining nearly all
> kinematic-reference depth gain: pose estimated from predicted anchor geometry
> transports that geometry more coherently than externally accurate motion
> expressed in a mismatched physical gauge.

**Verdict: REVISE.** The deployment defect is solved on the development split,
but gauge causality, coordinate equivalence, integrated runtime, and independent
confirmation remain required.
