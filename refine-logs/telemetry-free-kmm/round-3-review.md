# Round 3 Raw Review: Solver-Amortized Metric Motion

## Summary Assessment

The proposal now has a sound, falsifiable prerequisite: calibrated LAS2-L
geometry plus temporal correspondences and PnP can recover direct metric motion
without telemetry. Demoting conjugacy and treating the right eye as additional
image evidence are correct.

The learned method does not yet faithfully amortize the solver. PnP receives
metric anchor points and matched current coordinates, whereas the proposed
student receives only temporal correlations and multiplies its output by the
baseline. It therefore may learn dataset-level motion/depth statistics rather
than reproduce per-example calibrated geometry.

The primary student loss is solver-generated pseudo-label supervision, not
strict self-supervision. Dual-eye PnP can add different target rays and
corruption, but both solvers share the same left-derived surface and metric
gauge. A joint rig-PnP is preferable to unweighted midpoint fusion. Direct PnP
must be timed before a more complex student is justified.

## Scores

| Criterion | Score |
|---|---:|
| Problem Fidelity | 9/10 |
| Method Specificity | 6/10 |
| Contribution Quality | 5/10 |
| Frontier Leverage | 8/10 |
| Feasibility | 6/10 |
| Validation Focus | 6/10 |
| Venue Readiness | 5/10 |

**Weighted overall score: 6.5/10. Verdict: REVISE.**

## P0 Method Fixes

### Geometry-conditioned student

At each sampled anchor location, the student must receive evidence isomorphic
to the solver input:

\[
[X_0^L/B,\;K_L^{-1}\bar u,\;\Delta u_L,\;q_L,
\;\Delta u_R,\;q_R].
\]

This exposes metric anchor geometry, normalized rays, temporal displacement,
and match confidence. A correlation-only student is a required capacity-matched
control. Merely parameterizing `t=Bv` does not identify per-example scale.

### Immutable solver specification

Record detector parameters, descriptor matching, disparity interpolation,
spatial coverage, PnP flag, RANSAC threshold/confidence/iterations, positive
depth, exact acceptance rules, rectified-camera convention, failure behavior,
seed, per-pair inliers, pose, timing, and full failure denominator before
pseudo-label generation.

### Joint rig teacher

Retain independent left/right PnP for diagnostics, but robustly refine one rig
pose over the union of accepted left and right measurements. An unweighted
group midpoint is statistically weak and discards measurement counts.

## Contribution Boundary

Solver distillation is conventional by itself. The single defensible
paper-level contribution, if the experiments pass, is:

> A geometry-conditioned, pose-label-free amortization of calibrated stereo
> motion that removes framewise robot telemetry while retaining a substantial,
> coverage-constrained fraction of oracle metric-memory depth gain in
> endoscopic video.

Dual-eye PnP, conjugacy, four-view reprojection, and gating are supporting
teacher/safety machinery rather than independent contributions.

## Required Two-Stage Falsification

### Stage 0: direct-solver downstream gate

Run all offsets 1--19 over every dataset6 video. Disable memory on pose failure;
do not carry or compose a previous pose. Compare left PnP, right PnP, joint rig
PnP, and oracle pose in EPE/DTCE oracle-gap closure, pose error, failure rate,
coverage, and end-to-end latency. Stop if the best solver closes less than 30%
of either co-primary oracle gap. If direct PnP already meets the real-time
budget, delete the student.

### Stage 1: micro-distillation gate

Only after Stage 0 passes, train a short seed-0 geometry-conditioned student and
a capacity-matched correlation-only student on datasets1--5. On all dataset6
pairs, the proposed student must retain at least 80% of direct-solver gap
closure, retain at least 30% absolute gap closure, preserve metric scale, and be
materially faster. Dataset7 remains untouched confirmation.

## Gate Limitations

The feature-consistency gate is independent of LAS2-S disparity but not of the
pose estimator. Its common-mode safety must be tested by injecting translation
scales `{0,0.5,0.8,1.2,1.5,2}`, direction errors, and rotation errors, then
reporting false accepted coverage and downstream damage across texture,
specularity, motion, and offset strata.

## Simplification Decisions

- If PnP is fast enough, remove the learned student.
- If a student remains, feed it anchor geometry and matched rays.
- Replace midpoint fusion by joint rig-PnP.
- Do not train four-view residuals on solver-rejected samples until their loss
  landscape is validated.
- Keep conjugacy as a diagnostic only.
- Keep SAV, Flex, learned intrinsics, flow networks, and task vectors outside
  the causal pilot.
