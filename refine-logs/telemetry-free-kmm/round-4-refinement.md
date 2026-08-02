# Round 4 Refinement

# Gauge-Coherent Metric Memory (GC-MM)

## Research Question

Can a stereo-video depth system transport a high-quality metric anchor through
endoscopic motion without framewise robot kinematics, while remaining more
accurate and temporally stable than a strong per-frame stereo estimator?

GC-MM answers this with a controlled input contract: rectified stereo video and
the rig's one-time fixed calibration `(K_L,K_R,E,B)`. It consumes no robot pose,
encoder state, external tracker, optical flow, learned intrinsics, or pose label.
No test-time learning, depth optimization, or pose-graph optimization is used;
the fixed real-time PnP-RANSAC/LM geometric solve is permitted.
Static calibration is not an extra requirement relative to metric evaluation:
any disparity method needs `fB` to report depth in millimetres.

## Observed Failure that Motivates the Method

The earlier metric memory obtained strong gains but used robot kinematics. A
direct transplant of EndoDAV's monocular pose checkpoint did not solve this:
rotation transferred, but translation scale and learned intrinsics did not.

The key empirical observation is instead constructive. Metric anchor points
from the stereo predictor plus temporal image matches support accurate direct
PnP without pose input. All 76 estimated non-anchor pairs in SCARED dataset6
succeed; the four anchor frames are fixed identities,
and automatic-pose memory closes 92--109% of the downstream gain obtained with
robot pose.

## Main Mechanism: Predictor-Coherent Gauge

Let the physical surface and motion be `(X,R,t)`. A learned stereo predictor may
produce locally accurate geometry with an effective uniform scale perturbation
`Xhat=sX`. A motion estimated from this same geometry is equivariant:

\[
\operatorname{PnP}(sX,u)=(R,st),
\]

because

\[
\pi(RsX+st)=\pi(s(RX+t))=\pi(RX+t).
\]

Consequently, learned geometry and its automatically estimated translation
share one predictor gauge. Their transport commutes with uniform scale. In
contrast, applying independently calibrated physical translation directly to
biased predicted geometry gives

\[
\pi(RsX+t)\ne\pi(RX+t)
\]

in general. A physically more accurate external pose can therefore be less
coherent with the predicted surface used by memory.

This is not a claim that scale error disappears or that uncalibrated metric
depth becomes observable. It is a transport-equivariance claim: self-motion
estimated from the anchor predictor preserves the anchor's own geometric gauge
and moves its values to the correct image support.

## Algorithm

### Metric anchor

At anchor frame 0, frozen LAS2-L disparity is lifted with the fixed stereo
calibration to a dense left-camera point cloud. SIFT descriptors and the metric
3-D coordinate associated with every valid anchor keypoint are cached.

### Direct gauge-coherent motion

For current frame `t`, SIFT matches pair cached anchor points `Xhat_0` with
current left-image coordinates. EPNP-RANSAC followed by LM refinement estimates
one direct anchor-to-current transform `That_0t`. No poses are accumulated and
no robot signal participates. Exact parameters, failure behavior, and saved
denominators are frozen in `SOLVER_SPEC.md`.

### Metric rendering and correction

The transform moves the anchor cloud into the current camera. A fused CUDA
z-buffer produces transported depth and visibility. The transported disparity
corrects the LAS2-S current prediction with a fixed innovation scale. Failed
pose estimates disable memory rather than carrying a stale transform. The
dataset6 pilot has no pose failures.

The current positive system uses no learned pose network. Steady in-memory
motion estimation is 40.20 ms and CUDA rendering is 0.639 ms, giving about 24.5
FPS incremental throughput after warm-up. A PoseNet is therefore unnecessary
and is deleted from the method.

## Positive Causal Evidence

### Coordinate-path equivalence

Robot poses were exported as direct rectified transforms and passed through the
same `--relative_pose_file` interface as automatic PnP. On d6k1, all 20
rendered arrays are bitwise identical to the normal robot path: maximum and mean
absolute disparity differences are both 0.0. The renderer now uses one direct
transform convention, derives `x/y` calibration scales from actual dimensions,
supports separate `fx,fy`, validates frame names, and stores the solver and
calibration manifest. Coordinate convention is excluded as the explanation.

### End-to-end automatic-pose result

On SCARED dataset6 keyframes1--4, first 20 frames:

| Method | EPE (px) | Bad2 (%) | MAE (mm) | DTCE (mm) |
|---|---:|---:|---:|---:|
| LAS2-S current | 0.8897 | 7.7872 | 1.2737 | 1.0596 |
| GC-MM automatic pose | **0.7290** | **4.0433** | 1.0366 | **0.9088** |
| Kinematic-pose reference | 0.7151 | 3.6697 | **1.0301** | 0.9217 |

GC-MM reduces EPE 18.1%, Bad2 48.1%, depth MAE 18.6%, and DTCE 14.2%, with
improvements on all four clips and all four metrics. It retains 92.0% EPE,
90.9% Bad2, 97.3% MAE, and 109.3% DTCE of the kinematic-reference gain.

### Gauge perturbation result

Multiplying anchor disparity by `a` scales lifted geometry by `1/a`. Across a
six-point d6k1 sweep, observed PnP translation scales by exactly `1/a`, while
median reprojection changes by at most 0.006 pixels. Endpoint perturbations
`a=0.5,1,2` repeat successfully over all dataset6 clips. This intervention
directly verifies the predicted equivariance.

### Physical pose is not the sole downstream target

Across dataset6, automatic PnP has median translation-norm ratio 0.823 relative
to robot motion, yet its downstream memory is nearly identical and its macro
DTCE is lower. This is the expected signature of gauge coherence: pose error in
the robot coordinate system and transport error in the predictor coordinate
system are not equivalent objectives.

## Single Contribution Claim

**GC-MM is a predictor-coherent metric video-depth system that estimates direct
self-motion from its own stereo geometry, thereby removing kinematic telemetry
and preserving nearly all of the measured metric-memory gain at real-time
incremental speed.**

PnP, SIFT, and z-buffering are not claimed separately. The contribution is the
coupled estimation principle, its scale-equivariance analysis, and its causal
effect on metric video depth.

## Required Causal Controls

1. **No transport:** LAS2-S current prediction.
2. **Wrong motion:** identity-pose memory.
3. **External motion:** robot-pose memory with the identical predicted anchor.
4. **Decoupled scale:** perturb anchor geometry while holding robot translation
   fixed.
5. **Coupled scale:** apply the same perturbation and re-estimate PnP.
6. **Monocular learned pose:** EndoDAV zero-shot.
7. **Image-only PnP:** replace predicted metric anchor points with an arbitrary
   constant-depth surface to show that calibrated predicted geometry is needed.
8. **Shape-error boundary:** apply spatially varying disparity perturbations to
   measure where uniform-gauge equivariance ceases to protect transport.

The decisive plot is transport EPE/reprojection versus anchor scale for coupled
automatic pose and decoupled kinematic pose. Coupled projection should remain
stable; decoupled projection should degrade away from its compatible gauge.

## Reliability and Failure Accounting

The current pilot accepts a pose only with at least 12 RANSAC inliers and records
inlier spatial coverage, median reprojection, and positive-depth fraction. Every
pair with missing descriptors, invalid depth, or
failed PnP remains in the failure denominator. A failed frame uses LAS2-S only.

The gate is called solver confidence, not independent learned uncertainty.
Common-mode protection is evaluated by injected translation-scale, direction,
and rotation errors. Risk--coverage and error on accepted/rejected frames show
whether gating merely selects easy examples.

## Protocol

- Datasets1--5: train/adapt stereo components only.
- Dataset6: mechanism development, frozen solver parameters, and thresholds.
- Dataset7: confirmation of the newly frozen automatic-motion module. The paper
  discloses that the broader backbone/KMM system had prior development exposure.
- Datasets8--9: no further tuning or selection. Historical KMM exposure is
  disclosed; they are not described as a pristine full-system test.
- A separate calibrated stereo-video cohort is required for a genuinely
  untouched full-system confirmation.
- Flex: absent from the primary claim and causal validation.
- Seed 0 for every new pilot; multiple seeds only after a positive learned
  component is introduced. The current deterministic pose route has no learned
  seed sweep.

Primary metrics are EPE and DTCE, with Bad2, metric MAE, pose failure rate,
coverage, per-clip wins, risk--coverage, and full-system latency. Dataset7 must
improve both primary metrics, close at least 30% of both kinematic-control gaps,
and avoid majority negative transfer before any final-test access.

## Relationship to SAV and EndoDAV

SAV remains an important stereo-video system comparator. Like SAV, GC-MM needs
only the stereo images at each frame for prediction; for metric millimetre
output, both require the rig's fixed `fB`. GC-MM does not ask SAV or any video
model for external framewise pose.

EndoDAV supplies the useful lesson that endoscopic temporal images contain
motion information. Its monocular pose scale is not directly usable for metric
transport; GC-MM obtains predictor-coherent translation scale from the same
calibrated stereo geometry that memory transports.

## Scope and Thesis Narrative

The contribution is not called cross-device, universal, or calibration-free.
It is supported by a strict SCARED train/development/final protocol and later
tested on DREND only where its calibration/ground truth permits valid metric
evaluation.

The thesis story is problem driven:

1. natural-image stereo pretraining gives a strong starting estimator;
2. endoscopic training constructs a better spatial anchor/current pair;
3. metric memory improves video depth but reveals dependence on robot pose;
4. motion estimated from the predictor's own metric geometry removes that
   dependency;
5. scale-equivariance explains why coupled automatic motion preserves transport
   even when physical pose scale differs;
6. dataset6 evidence shows large, clip-consistent spatial and temporal gains at
   real-time incremental speed.

This is a single system and mechanism built in response to a measured deployment
failure, not two isolated datasets inflated into a universal theory.
