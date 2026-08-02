# Final Round Raw Review: Telemetry-Free Metric Memory

## Summary Assessment

The code and dataset6 result resolve the narrow deployment critique. KMM no
longer requires framewise robot telemetry to obtain its development-set gain.
Automatic motion uses rectified images, frozen anchor disparity, and fixed rig
calibration; all 76 non-anchor estimates succeed; memory retains 92--109% of
the kinematic-reference gain; and coordinate, calibration-scale, frame-index,
and renderer-path confounds have been materially eliminated.

The strongest scientific interpretation is more conservative than a
"predictor-coherent gauge" headline. Uniform PnP scale equivariance is exact and
verified, but the preliminary d6k1 GT-anchor experiment does not support anchor
prediction scale as the cause of the PnP/robot discrepancy: median translation
ratio changes only from 0.949 to 0.946. Tissue deformation, robot/image timing,
hand-eye residual, and pose insensitivity remain competing explanations.

The strongest defensible proposal is:

> A fixed, real-time calibrated 3-D-to-2-D solve can replace robot kinematics in
> endoscopic metric stereo memory, retaining nearly all kinematic-reference
> depth gain by estimating direct image-consistent anchor transport from the
> video itself.

Gauge equivariance should remain a formal property and robustness analysis, not
the primary causal explanation.

## Scores

| Criterion | Score |
|---|---:|
| Problem Fidelity | 10/10 |
| Method Specificity | 8/10 |
| Contribution Quality | 6/10 |
| Frontier Leverage | 8/10 |
| Feasibility | 8/10 |
| Validation Focus | 7/10 |
| Venue Readiness | 6/10 |

**Weighted overall score: 7.7/10. Verdict: REVISE.**

## Problem Fidelity

The original bottleneck is solved directly: no robot/encoder input, learned
intrinsics, monocular depth, pose accumulation, speculative PoseNet, task
vectors, or extra feature backbone. Static calibration is fixed metadata needed
for metric stereo. The output transform is effective image transport, not
necessarily navigation-quality physical camera pose.

The proposal correctly permits fixed real-time PnP-RANSAC/LM while excluding
test-time learning, depth fitting, and pose-graph optimization.

## Method Specificity

Resolved issues:

- one direct rectified transform convention for robot and automatic motion;
- bitwise coordinate-path equivalence over all 20 d6k1 outputs;
- automatically derived `x/y` scales and separate `fx,fy`;
- frame-name validation;
- calibration/solver manifest;
- positive-depth and inlier-spread diagnostics;
- correct 76 estimated plus four anchor count.

Remaining code blockers identified by review:

1. invalid pose files abort instead of per-frame LAS2-S fallback;
2. optional track code uses an undefined `focal` after the `fx/fy` refactor;
3. saved diagnostics are not yet a frozen acceptance gate;
4. anchor provenance and exact primary command should be stored.

The first, second, and fourth issues were fixed immediately after this review;
a 3-frame injected-failure test confirms exact LAS2-S fallback on the invalid
frame and active memory on the next valid frame.

## Contribution Quality

The implementation can be described dismissively as standard RGB-D PnP plus
z-buffer fusion. The counterweight is the strong controlled downstream result,
not novelty of the parts.

What is proven:

- PnP translation co-scales with uniformly scaled anchor geometry;
- rotation, inliers, and reprojection remain effectively invariant;
- automatic pose and its anchor geometry therefore share a coherent uniform
  scale gauge;
- video-derived effective transport removes telemetry on d6.

What is not proven:

- LAS2's real scale bias causes the PnP/robot mismatch;
- gauge coherence causes the EPE/DTCE result;
- the estimate is a physically accurate surgical-navigation pose;
- uniform equivariance protects against nonuniform shape error.

Recommended framing: Telemetry-Free Metric Memory is primary; scale
equivariance is a supporting proposition. Retain a gauge headline only after
all-d6 GT-anchor, inlier scale correlation, scale-adjusted robot pose, temporal
shift, and transform-interpolation controls support it.

## Frontier Leverage and Feasibility

The final route uses LAS2-L once for an accuracy-critical anchor, LAS2-S for the
current fallback, SIFT/PnP for direct transport, and CUDA KMM for dense memory.
Deleting the student, dual-eye algebra, DINO, and learned gate is correct.

Incremental runtime is credible: motion 40.20 ms mean and CUDA rendering 0.639
ms, about 24.5 FPS. Full streaming runtime still requires an integrated
measurement including preprocessing, LAS2-S, overlap, output update, cold
start, and p95.

## Validation Focus

Strengths:

- dataset6 explicitly development;
- dataset7 only new-motion-module confirmation;
- historical broader-system d7/d8/d9 exposure disclosed;
- independent calibrated cohort required for pristine confirmation;
- kinematic reference terminology;
- four-clip/four-metric wins;
- causal coordinate and scale interventions.

Required controls before the strongest paper claim:

- identity and temporally shuffled pose;
- interpolation between kinematic and PnP transforms;
- fixed-geometry translation-scale perturbations;
- all-d6 GT-anchor PnP;
- robot versus PnP reprojection on shared GT-depth points;
- robot temporal shifts `t-1,t,t+1`;
- scale-adjusted robot translation;
- coupled/decoupled downstream scale sweeps;
- frozen minimal global validity thresholds and failure/coverage reporting.

## Venue Readiness

A score near 9 requires frozen dataset7 confirmation, true per-frame fallback,
integrated streaming runtime, identity/pose-sensitivity controls, either causal
gauge validation or demotion, and a genuinely independent calibrated cohort.
Algorithmic novelty remains modest; a medical imaging, surgical vision, or
applied vision venue is more natural unless the gauge principle generalizes
across predictors/domains.

## Audit of the Dataset6 Result

Telemetry removal is genuine. The estimator reads left video, stereo-predicted
anchor disparity, and one-time calibration only. Automatic and kinematic runs
share anchor, current prediction, direct renderer, calibration, innovation,
horizon, resolution, metrics, and masks. Coordinate-path equivalence eliminates
the largest implementation confound.

The result resolves:

> KMM's gain is unusable without framewise robot kinematics.

It does not yet resolve unseen-cohort robustness, severe occlusion/texture
failure, physical pose accuracy, nonrigid transport, pristine full-system test
performance, or fully integrated streaming throughput.

## Strongest Defensible Proposal

**Recommended title:** Telemetry-Free Metric Memory via Direct Calibrated Stereo
Transport.

**Central claim:** A direct calibrated PnP estimate constructed from frozen
stereo anchor geometry and temporal matches can replace framewise robot
kinematics in short endoscopic stereo memory. Across all four SCARED dataset6
development clips it improves spatial and temporal depth over a strong
framewise stereo baseline, succeeds on all 76 non-anchor pairs, and retains
more than 90% of matched kinematic-reference gain at about 24.5 FPS incremental
throughput.

**Supporting analysis:** scale equivariance, coordinate-path equivalence,
physical-pose versus transport-pose distinction, and deterministic fallback.

**Non-claims:** no new PnP algorithm, physical navigation pose,
calibration-free metric recovery, universal nonrigid model, pristine final test,
or proof that LAS2 scale bias explains the PnP/robot discrepancy.

## Precise Blockers to 9/10

1. no frozen confirmation result;
2. no independent pristine full-system cohort;
3. unresolved gauge causality;
4. no final identity/pose-sensitivity table;
5. failure fallback was missing at review time;
6. full streaming FPS is inferred rather than measured;
7. method novelty is primarily systems/geometric integration.

Adding PoseNet, dual-eye algebra, more benchmarks, or a learned confidence gate
would not solve these blockers.

## Final Answer to the Telemetry Critique

**Yes: the code and dataset6 result resolve the telemetry critique on the
allowed development split.** The framewise robot-pose dependency is replaced by
a video-and-fixed-calibration estimator under a controlled renderer comparison,
with essentially all useful kinematic-reference gain retained.

What remains is publication validation and mechanism attribution, not proof
that telemetry can be removed.
