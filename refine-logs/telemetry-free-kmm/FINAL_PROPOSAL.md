# Final Proposal

# Telemetry-Free Metric Memory via Direct Calibrated Stereo Transport

## Objective

Build a high-accuracy, temporally stable, metric stereo-video depth system for
endoscopy that preserves the best spatial estimate across time without
framewise robot kinematics.

Deployment receives only:

1. rectified left/right video;
2. fixed rig calibration `(K_L,K_R,E,B)` used for rectification and metric
   disparity conversion.

It receives no robot pose, encoder state, external tracker, GT depth, learned
intrinsics, optical flow, or pose label. No test-time learning, depth fitting,
or pose-graph optimization is used; a fixed real-time PnP-RANSAC/LM geometric
solve is permitted.

The system is telemetry-free, not calibration-free. SAV can predict disparity
without explicit calibration, but both SAV and this method require fixed `fB`
to turn disparity into millimetres.

## Problem-Driven Method

### 1. Asymmetric metric stereo

LAS2-L is used once at an anchor frame to obtain the accuracy-critical metric
surface. LAS2-S supplies the fast current-frame prediction and complete fallback.
Fixed calibration lifts valid anchor disparity to a left-camera point cloud.

### 2. Direct image-consistent transport

Anchor SIFT descriptors and their 3-D points are cached. At each current frame,
SIFT matches provide 3-D--2-D correspondences. EPNP-RANSAC followed by LM
refinement estimates one direct rectified anchor-to-current transform. Poses are
never accumulated. The output is an effective surface-transport transform; it
is not claimed to be navigation-quality physical camera pose.

The frozen acceptance rule is:

- at least 12 RANSAC inliers;
- median reprojection at most 1.0 pixel;
- positive-depth fraction at least 0.99;
- inlier bounding-box area at least 0.25 of the frame.

A failed frame writes the unchanged LAS2-S prediction with zero memory coverage.
An injected invalid-pose test confirms exact per-frame fallback and recovery on
the next valid frame.

### 3. Metric memory

The direct transform moves the dense anchor cloud into the current camera. A
CUDA z-buffer resolves visibility and converts transported depth back to
disparity. A fixed innovation coefficient corrects the current LAS2-S estimate;
uncovered or invalid frames remain LAS2-S.

Robot and automatic motion use the same direct rectified transform interface.
Exported robot-relative poses reproduce the normal robot path bitwise over 20
frames, excluding coordinate convention as a comparison confound.

## Supporting Formal Property

For uniform anchor-geometry scale `s>0`, pinhole transport is equivariant:

\[
\widehat X=sX,\qquad
\operatorname{PnP}(sX,u)=(R,st),
\]

and

\[
\pi(R\widehat X+st)=\pi(s(RX+t))=\pi(RX+t).
\]

The intervention is verified over disparity multipliers 0.5--2.0: PnP
translation follows the exact inverse disparity scale while rotation and
reprojection remain effectively invariant. This property explains why the
automatic transport is robust to a common uniform rescaling of its own anchor.

It is not used as a proven explanation of the real automatic/robot discrepancy.
A preliminary d6k1 GT-anchor control changes median translation ratio only from
0.949 to 0.946, so deformation, timing, calibration residual, and downstream
pose tolerance remain viable causes. The primary claim is empirical telemetry
removal, not gauge causality.

## Positive Development Result

Protocol: SCARED dataset6 keyframes1--4, first 20 frames; frozen LAS2-L anchor,
LAS2-S current prediction, innovation 0.75; 76 estimated non-anchor pairs plus
four fixed identity anchors.

| Method | EPE (px) | Bad2 (%) | MAE (mm) | DTCE (mm) |
|---|---:|---:|---:|---:|
| LAS2-S current | 0.8897 | 7.7872 | 1.2737 | 1.0596 |
| Automatic Telemetry-Free MM | **0.7290** | **4.0433** | 1.0366 | **0.9088** |
| Kinematic-pose reference | 0.7151 | 3.6697 | **1.0301** | 0.9217 |

The automatic system improves all four clips on all four metrics. Relative to
the framewise baseline, it reduces EPE 18.1%, Bad2 48.1%, depth MAE 18.6%, and
DTCE 14.2%. It retains 92.0%/90.9%/97.3%/109.3% of the matched kinematic
reference improvement in EPE/Bad2/MAE/DTCE.

All 76/76 non-anchor PnP estimates pass. At frame19, the four clips retain
314/234/287/406 inliers with median reprojection 0.309/0.360/0.416/0.468 pixels.

## Runtime

After warm-up on d6k1:

- SIFT detection + matching + PnP: 40.20 ms mean, 39.56 ms median, 44.36 ms p95;
- PnP alone: about 2.4 ms steady state;
- CUDA memory rendering: 0.639 ms mean;
- incremental motion plus memory: approximately 24.5 FPS.

This passes the declared 15-FPS module gate. The paper will call this
incremental real time until one integrated streaming benchmark includes image
preprocessing, LAS2-S, CPU/GPU overlap, output update, cold start, mean/p50/p95,
hardware, and memory.

## Contribution Claim

> Direct calibrated image-consistent transport removes framewise robot
> telemetry from endoscopic metric stereo memory while retaining nearly all
> matched kinematic-reference depth gain at real-time incremental speed.

The scientific unit is the complete downstream metric-video mechanism and its
controlled evidence. SIFT, PnP, scale equivariance, LAS2, and z-buffering are not
claimed as individually new algorithms.

## Explicit Non-Claims

- no calibration-free metric scale;
- no new PnP solver;
- no physical navigation pose;
- no universal rigid or nonrigid endoscopy model;
- no universal cross-device theory from SCARED and Flex;
- no proof that LAS2 scale bias causes the automatic/robot difference;
- no pristine full-system final result yet.

## Validation Protocol

- Datasets1--5: stereo training/adaptation only.
- Dataset6: automatic-motion development and threshold freezing.
- Dataset7: one frozen confirmation of the new motion module; broader historical
  system exposure is disclosed.
- Datasets8--9: no further training, tuning, routing, or selection; historical
  KMM exposure is disclosed.
- Independent calibrated stereo-video cohort: required for a genuinely pristine
  full-system confirmation.
- Flex is absent from the causal story. DREND is used only where calibration and
  GT permit valid metric video evaluation.

Co-primary metrics are EPE and DTCE. Also report Bad2, metric MAE, 76-pair
failure denominator, accepted coverage, per-clip wins, risk--coverage, pose
diagnostics, and integrated runtime.

## Next Claim-Deciding Experiments

Before submission:

1. freeze and run dataset7 once;
2. benchmark the integrated stream;
3. add identity, temporally shuffled, and transform-interpolation controls;
4. inject incoherent translation scale at fixed geometry;
5. extend GT-anchor, robot temporal-shift, scale-adjusted robot, and
   coupled/decoupled scale controls only to determine whether gauge causality is
   supported or rejected;
6. confirm on an independent calibrated cohort.

The route stops or is reframed if dataset7 fails to improve both EPE and DTCE,
retains less than 30% of either kinematic-reference improvement, or shows
majority negative transfer. No PoseNet, dual-eye algebra, or learned confidence
gate is added unless a measured failure specifically requires it.

## Thesis Narrative

1. Strong natural-image stereo pretraining supplies a capable starting point.
2. Endoscopic training improves the spatial anchor/current estimates.
3. Metric memory exposes a deployment defect: dependence on robot pose.
4. Direct calibrated 3-D--2-D transport estimated from video removes that
   dependence.
5. Scale-equivariance characterizes a precise robustness property without
   overclaiming the cause of real motion mismatch.
6. Controlled dataset6 evidence shows clip-consistent spatial and temporal
   gains with near-kinematic performance and real-time incremental compute.

This is one system constructed in response to observed failures, not a pair of
isolated datasets inflated into a universal story.
