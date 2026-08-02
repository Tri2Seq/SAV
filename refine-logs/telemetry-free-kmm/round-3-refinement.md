# Round 3 Refinement

# Telemetry-Free Metric Memory (TF-MM)

## Problem and Input Contract

TF-MM targets high-accuracy, temporally stable, metric stereo-video depth for
endoscopy. The prior KMM implementation consumed framewise robot kinematics.
TF-MM must instead estimate every direct anchor-to-current transform from the
stereo video itself.

Deployment inputs are exactly:

1. the rectified left/right video;
2. the rig's one-time fixed `K_L,K_R,E,B`, already required for rectification
   and conversion of disparity to millimetres.

It does not consume robot pose, encoder data, external tracking, optical flow,
ground-truth depth, or online ground-truth alignment. It is telemetry-free, not
physically impossible calibration-free scale.

## Stage-0 Result: the Defect Is Already Removed

The fixed left metric-PnP solver was run on all 80 anchor/current pairs in
SCARED dataset6 keyframes1--4. It uses frozen LAS2-L anchor disparity, SIFT
temporal matches, and PnP-RANSAC. Robot poses are absent from estimation and
used only for the oracle control.

| Method | EPE | Bad2 | MAE | DTCE |
|---|---:|---:|---:|---:|
| LAS2-S current | 0.8897 px | 7.787% | 1.2737 mm | 1.0596 mm |
| TF-MM with automatic pose | **0.7290** | **4.043%** | 1.0366 mm | **0.9088 mm** |
| TF-MM with robot pose | 0.7151 | 3.670% | **1.0301 mm** | 0.9219 mm |

Automatic pose succeeds on 80/80 pairs, improves all four clips, and closes
92.0%/90.9%/97.3%/109.5% of the robot-pose oracle gap in EPE/Bad2/MAE/DTCE.
Therefore telemetry-free metric transport is no longer a speculative proposal;
it is a positive measured result.

## Single Scientific Contribution

**TF-MM turns a strong framewise stereo estimator into a deployable metric
video estimator by lifting its anchor disparity to metric geometry, estimating
direct self-motion from that same calibrated evidence, and accepting temporal
memory only where input-only reprojection checks support it.**

The claim is end-to-end and coverage constrained: the system removes kinematic
telemetry while retaining a measured fraction of oracle memory gain. It does
not claim that PnP, stereo conjugacy, or solver distillation is new in isolation.

## Minimal Method

### 1. Metric anchor

Frozen LAS2-L predicts anchor disparity. Fixed rig calibration lifts valid
pixels to `X_0^L`. LAS2-S supplies the real-time current-frame fallback. The
successful asymmetric anchor/current structure is unchanged.

### 2. Direct automatic motion

Anchor-to-current correspondences pair `X_0^L` with current normalized image
rays. A robust calibrated solver estimates one direct SE(3) transform; poses
are never accumulated. Failed estimates disable memory for that frame.

The current reference implementation uses SIFT and PnP exactly as frozen in
`SOLVER_SPEC.md`. This is the accuracy teacher and direct baseline.

### 3. Metric rendering and fallback

The estimated transform transports the anchor point cloud into the current
left camera. A CUDA z-buffer resolves visibility. On accepted support, the
transported metric depth corrects LAS2-S disparity; elsewhere LAS2-S remains
unchanged. The current automatic result uses identical renderer, anchor,
fallback, and innovation scale as the robot-pose control.

## Real-Time Route: Simplest Mechanism First

The CPU SIFT reference is approximately 1 FPS. Before learning another network,
replace SIFT with temporal matching of the frozen LAS2 feature tensors that are
already computed for stereo inference:

1. cache anchor descriptors and anchor metric points;
2. extract mutual temporal matches on GPU from one frozen 1/8 or 1/16 LAS2
   feature level;
3. solve PnP-RANSAC on the resulting correspondences;
4. retain the same failure behavior and metric renderer.

Feature level and one matching threshold are selected on dataset6. The
real-time target is predeclared as at least 15 FPS for motion estimation and
rendering, excluding the already-required stereo forward pass. If reused-feature
PnP reaches this target while retaining at least 80% of the SIFT solver's gap
closure, no learned pose network is added.

## Conditional Geometry-Conditioned Amortization

A student is permitted only if reused-feature PnP misses the runtime target.
It must receive the evidence that makes PnP metric, not correlations alone.
For each of at most 1024 matched anchor samples, construct

\[
e_i=[X_{0,i}^L/B,\ K_L^{-1}\bar u_{0,i},\
K_L^{-1}\bar u_{t,i},\ q_i,\ \Delta u_i].
\]

A shared three-layer MLP embeds each correspondence; confidence-weighted mean
and max pooling produce one set representation; a two-layer head emits the
direct six-dimensional twist. This is one trainable component. Translation is
expressed in baseline units, but metric identifiability comes from `X_0^L/B`
and current rays, not the output units.

Training on datasets1--5 uses accepted SIFT/PnP poses as solver-generated
pseudo-labels. This is called pose-label-free solver distillation, not strict
self-supervision. A capacity-matched student with geometry fields removed is
the compulsory control.

The student proceeds only if it retains at least 80% of direct-solver EPE and
DTCE gap closure, remains above 30% absolute closure, and materially exceeds
the direct solver's deployment speed. Otherwise it is deleted.

## Optional Second-Eye Evidence

The current positive result is left temporal PnP. Right-eye PnP is an ablation,
not required machinery. Right anchor source points are produced only by
transforming/splatting the left metric surface through `E`; no right disparity
is invented. If right measurements add value at matched accepted coverage, a
joint robust rig-PnP refines one transform over the union of left and right
bearing residuals. If not, the entire dual-eye pose branch is removed.

The right eye is claimed only to add complementary image observations under
occlusion/specularity, never an independent metric gauge.

## Input-Only Reliability

The automatic result above is currently ungated beyond PnP-RANSAC. The final
gate may use:

- PnP inlier count and spatial distribution;
- robust inlier reprojection error;
- positive-depth fraction;
- left and, if retained, right feature reprojection residual;
- z-buffer visibility.

It is independent of LAS2-S disparity, but not described as independent of the
motion features. Common-mode safety is measured rather than assumed by
injecting translation scales `{0,0.5,0.8,1.2,1.5,2}`, direction errors, and
rotation errors. Report false accepted coverage and KMM damage; a gate fails if
it retains high support when memory is worse than LAS2-S.

## Claim-Driven Evaluation

### Split discipline

- Datasets1--5: pseudo-label/student training only.
- Dataset6: solver, feature, threshold, and runtime selection.
- Dataset7: one untouched development confirmation after the route is frozen.
- Datasets8--9: final test only; never used for training, tuning, routing, or
  selection.
- Flex is outside the primary causal story.

### Required comparators

- LAS2-S per frame;
- identity-pose memory;
- EndoDAV zero-shot pose;
- frozen SIFT metric PnP;
- reused-LAS2-feature PnP;
- geometry-conditioned student only if needed;
- robot-pose oracle KMM;
- SAV as a separately reported full-system reference, not the pose-mechanism
  control.

### Co-primary system evidence

Report EPE, Bad2, metric MAE, DTCE, accepted coverage, per-clip win rate,
risk--coverage, gap closure, pose failure rate, and total latency. The final
method must improve EPE and DTCE on dataset7, close at least 30% of both oracle
gaps, retain median support at least 50% of oracle-visible support, and avoid a
majority of negative-transfer clips.

## Falsification and Stop Rules

1. Stop right-eye development if it does not beat left-only PnP at matched
   coverage.
2. Stop student development if reused-feature PnP reaches 15 FPS and the gain
   floor.
3. Stop the student if explicit geometry does not beat the correlation-only
   control or if it retains less than 80% of the solver's gap closure.
4. Stop deployment gating if injected common-mode failures remain confidently
   accepted.
5. Do not access dataset7 until the dataset6 implementation and thresholds are
   frozen; do not access datasets8--9 until after dataset7 confirmation.

## Contribution Boundary and Thesis Story

The resulting narrative is concrete rather than dataset-inflated:

1. a natural-image-pretrained stereo backbone gives strong zero-shot disparity;
2. endoscopic adaptation improves the spatial anchor/current estimates;
3. metric memory exposes a deployment defect—external kinematic pose;
4. calibrated stereo geometry supplies automatic direct metric motion;
5. the automatic estimator empirically retains nearly all oracle memory gain;
6. reused features or geometry-conditioned amortization restores real-time
   operation without changing the metric evidence.

This is one system constructed in response to measured failures. No universal
cross-device theory is inferred from two datasets.
