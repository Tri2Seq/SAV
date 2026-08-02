# Round 2 Refinement

## Decisions Taken from Review

1. Stereo conjugacy is demoted from a scale-observability claim to a diagnostic
   consistency relation. It is no longer the named contribution.
2. Metric scale is acquired explicitly from calibrated stereo triangulation,
   not from the conjugacy loss or the parameterization `t=Bv`.
3. A successful label-free metric solver is used as the training teacher. The
   trainable estimator amortizes this solver instead of being expected to
   discover metric motion from a fragile photometric objective.
4. Right-view observations are constructed explicitly from the left teacher
   surface by transformation, projection, splatting, and z-buffering. They are
   additional image evidence, not an independent depth teacher.
5. Dataset6 is the only selection/audit split. Dataset7 is an untouched
   development confirmation. Datasets8--9 remain frozen final tests.
6. Flex and the cross-device/task-direction narrative remain deleted.

# Revised Proposal: Solver-Amortized Metric Motion for Stereo Video Memory

## Problem Anchor

The existing metric-memory gain uses externally supplied framewise robot poses.
The revised system must estimate the direct anchor-to-current rigid motion from
the rectified stereo video and then transport cached metric geometry, while
receiving no robot pose, encoder state, optical flow, or online optimizer at
deployment.

The required fixed rig metadata are stated rather than hidden: `K_L`, `K_R`,
the baseline, and the constant left-to-right transform `E`. This is the same
calibration needed to rectify the pair and convert any pixel disparity,
including SAV's, into millimetres. The contribution is telemetry-free metric
video depth, not physically unidentifiable calibration-free scale.

## Empirical Feasibility Gate Already Passed

On the permitted validation sequence dataset6/keyframe1, SIFT temporal matches,
frozen LAS2-L anchor disparity, and PnP-RANSAC recovered direct metric motion
without pose input:

| Offset | Inliers | Rotation error | Translation cosine | Scale ratio |
|---:|---:|---:|---:|---:|
| 1 | 492 | 0.084 deg | 0.897 | 1.268 |
| 6 | 400 | 0.116 deg | 0.996 | 0.971 |
| 19 | 310 | 0.195 deg | 0.999 | 0.963 |

Ground-truth poses were used only to score these estimates. This positive result
changes the next question from "can a network discover metric scale?" to "can
the successful metric solver be made real-time and robust enough to recover the
oracle-memory depth gain?"

## Method Thesis

**Calibrated stereo depth turns temporal 2-D matches into a label-free metric
motion solver; dual-eye solver consensus supplies robust pseudo-pose targets,
and a compact joint temporal head amortizes those targets for real-time metric
memory. Four-view reprojection is retained as a residual test of the predicted
motion, not misrepresented as an independent source of metric scale.**

## Frozen Components

- LAS2-L disparity at both frames for offline pseudo-pose generation.
- The exact LAS2 feature tensors and preprocessing used by the deployed stereo
  branch, after an explicit L/S feature-compatibility test.
- LAS2-L anchor prediction, LAS2-S current fallback, metric lift, splat,
  z-buffer, and fusion.
- One-time rig calibration `(K_L,K_R,E)`.

No learned intrinsics, second depth network, optical flow network, uncertainty
head, task vector, or appearance branch is added.

## Stage A: Label-Free Dual-Eye Metric Teacher

For every training pair `(0,t)`, frozen LAS2-L disparity produces left-anchor
metric points

\[
X_0^L=\Pi^{-1}(u_0^L,d_0^L;K_L,B).
\]

Two direct, non-accumulating pose hypotheses are computed.

### Left temporal solver

Robust anchor/current left-image feature matches provide 3-D--2-D pairs
`(X_0^L,u_t^L)`. PnP-RANSAC estimates `T_L^{pnp}`.

### Right temporal solver

The same left surface is transformed and projected into the right anchor:

\[
X_0^R=E X_0^L,\qquad u_0^R=\pi(K_R X_0^R).
\]

Forward splatting and a z-buffer define valid right-anchor source points.
Right temporal matches yield `(X_0^R,u_t^R)` and an estimate `T_R^{pnp}`. It is
converted to the left frame as

\[
\widetilde T_L^{pnp}=E^{-1}T_R^{pnp}E.
\]

This right solver adds a second image observation with different specular and
occlusion corruption, but shares the same left-derived metric surface. No
right-reference disparity is invented and stereo inputs are not silently
swapped.

### Teacher acceptance and fusion

A pseudo pose is accepted only if both solvers meet predeclared inlier-count,
reprojection-error, positive-depth, and cross-eye agreement thresholds. The
group midpoint is

\[
T^{teach}=T_L^{pnp}\exp\left[\tfrac12
\log\left((T_L^{pnp})^{-1}\widetilde T_L^{pnp}\right)\right].
\]

Single-eye high-confidence estimates are retained only for a separately marked
low-confidence curriculum; they do not define validation thresholds. The
teacher uses no robot pose. Robot poses are reserved for evaluating teacher
precision/coverage on dataset6.

## Stage B: One Real-Time Amortized Pose Component

One compact head consumes left and right temporal correlations from frozen
stereo features and emits a single direct anchor-to-current left-frame twist.
The architecture is fixed before training:

- channel-normalized 1/8 or 1/16 frozen feature tensors, selected once by the
  dataset6 runtime/accuracy audit;
- local bidirectional temporal correlations of radius 4 for each eye;
- concatenated left/right correlations;
- three stride-2 residual convolution blocks, global average pooling, and one
  six-dimensional output layer;
- translation represented in baseline units and mapped back by `t=Bv`.

The primary training loss is metric solver distillation on accepted pseudo
poses:

\[
\mathcal L_{pose}=\left\|
W\log\left((T^{teach})^{-1}T_\phi\right)
\right\|_1,
\]

where `W` expresses rotation in radians and translation in baseline units. A
coarse four-view feature reprojection term remains active on all examples to
use samples rejected by the sparse teacher. Each view path is normalized by its
own valid count. A support-deficit penalty prevents the model from improving
loss by shrinking visibility:

\[
\mathcal L_s=\lambda_s\max(0,0.4-c)^2.
\]

The right proxy surface and current right visibility are always created by
explicit transform/splat/z-buffer operations. No four-view term is called an
independent metric teacher.

## Deployment and Fail-Safe Memory

At deployment the PnP teacher and robot pose are absent. The compact head runs
once on the two temporal correlations and predicts `T_phi`. Anchor geometry is
warped into both current eyes. Pixel support is accepted only when it is visible
and has small robust feature reprojection residual in both eyes. LAS2-S current
disparity is not used by this decision. Rejected pixels use the per-frame
stereo prediction.

The gate is explicitly tested against injected common-mode translation-scale
errors. A method fails if it protects aggregate EPE merely by accepting easy
pixels or if identical wrong left/right motion passes at high coverage.

## Causal Experimental Ladder

No pose-head training begins before the solver is integrated into KMM on
dataset6.

1. **Identity memory**: establishes the cost of missing motion.
2. **EndoDAV zero-shot**: shows what monocular pose transfers.
3. **Left-only metric PnP**: current positive feasibility baseline.
4. **Dual-eye metric PnP**: tests whether the second eye improves difficult
   cases and downstream depth.
5. **Amortized left-only student**: controls for network capacity.
6. **Amortized dual-eye student**: tests the proposed two-eye evidence.
7. **Oracle robot pose**: defines the attainable KMM gain.

For the student, ablate pose distillation, two-eye input, four-view residual,
and two-eye deployment gate one at a time. Stereo conjugacy may be reported as
an agreement statistic but is not a headline contribution.

## Split and Training Protocol

- Train pseudo-teacher/student only on datasets1--5.
- Select feature level, matching thresholds, loss weights, and gate thresholds
  only on dataset6.
- Freeze all choices before one untouched confirmation on dataset7.
- Use seed 0 until the causal result is positive.
- Access datasets8--9 once for final reporting only; never train, tune, route,
  or select with them.
- Flex is not used in the primary method. At most it can later be a static
  pretraining control with no cross-device claim.

## Claim-to-Evidence Contract

### Claim 1: metric self-motion requires no framewise telemetry

Report rotation error, translation direction, translation scale, failure rate,
and latency. The dual-eye solver must improve teacher precision/coverage over
left PnP, especially in low-texture and high-specularity strata. The amortized
student must match the solver's downstream performance at materially lower
latency.

### Claim 2: predicted motion recovers useful video-depth gain

For lower-is-better metric `m`, report

\[
G_m=(m_{base}-m_{pred})/(m_{base}-m_{oracle}).
\]

EPE and DTCE are co-primary. The seed-0 continuation gate is at least 30%
oracle-gap closure on both, median accepted coverage at least 50% of
oracle-visible support, per-clip 10th-percentile coverage at least 25%, and no
majority of negative-transfer clips. Also report Bad2, metric MAE,
risk--coverage, error on accepted/rejected pixels, and gains versus offset.

### Claim 3: the second eye contributes robustness, not decorative algebra

At identical head capacity and teacher budget, dual-eye solver/student must
beat left-only solver/student in pose failure rate or downstream oracle-gap
closure. Improvements must be stratified by stereo photometric discrepancy,
texture, specularity, occlusion, and temporal offset. If this controlled gain
does not appear, delete the dual-eye mechanism claim and retain direct metric
PnP only as a telemetry-removal baseline.

## Immediate Stop/Go Experiment

Run the already validated left PnP poses through the existing KMM on all
dataset6 video clips, then add the right solver. Continue to the student only
if direct estimated pose closes at least 30% of the oracle EPE and DTCE gaps at
the coverage floors. This is cheaper and more decisive than another learning
rate sweep.

## Contribution Boundary

The proposal does not claim new projective geometry, calibration-free metric
scale, or a universal cross-device theory. Its scientific contribution must be
demonstrated as an endoscopic stereo-video estimation mechanism: sparse
calibrated stereo evidence produces label-free metric motion supervision, a
joint two-eye head amortizes it, and a two-eye residual gate converts it into
safe temporal depth improvement. If controlled experiments show only the
expected benefit of fine-tuning, the mechanism claim is rejected.
