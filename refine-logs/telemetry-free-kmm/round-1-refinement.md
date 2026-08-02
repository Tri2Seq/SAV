# Round 1 Refinement

## Problem Anchor

- **Bottom-line problem:** Build a high-accuracy, real-time, metric stereo-video depth estimator for endoscopy that improves spatial disparity accuracy and temporal stability over strong pretrained stereo baselines on held-out SCARED videos.
- **Must-solve bottleneck:** The current KMM gain depends on framewise robot kinematics. A deployable method must infer the anchor-to-current camera motion from the rectified stereo video itself, without consuming robot pose, encoder readings, optical flow, or test-time optimization.
- **Non-goals:** We do not claim that absolute metric scale can be recovered from uncalibrated images alone; the fixed intrinsics and baseline required to rectify a stereo rig and convert disparity to millimetres remain rig metadata. We do not build a second monocular-depth system, and we do not treat two datasets as evidence for a universal cross-device task-vector theory.
- **Constraints:** Reuse strong pretrained stereo modules; at most one new trainable pose component; real-time deployment; train on SCARED datasets1--5, select on datasets6--7, and reserve datasets8--9 for final evaluation. FlexEndoStereo cannot support video-motion learning because it is static and is not part of the primary mechanism claim.
- **Success condition:** On datasets6--7, a pose inferred only from stereo video must retain a substantial fraction of oracle-kinematic KMM's gain over the per-frame stereo baseline, improve at least two of EPE/Bad2/metric-MAE/DTCE, and fail safely through a deterministic confidence gate. Only after this gate passes is the frozen method evaluated once on datasets8--9.

## Anchor Check

- **Original bottleneck:** remove framewise robot motion input without sacrificing the metric KMM gain.
- **Why the revision still addresses it:** it replaces a monocular black-box pose regressor with one shared stereo-feature pose head evaluated independently on the two eyes and linked by the fixed stereo extrinsic. The output remains the direct anchor-to-current metric transform consumed by KMM.
- **Suggestions rejected as drift:** we do not turn the paper into generic pose estimation, calibration prediction, monocular video depth, or deformable reconstruction. SAV remains a system reference rather than the novelty foil.

## Simplicity Check

- **Dominant contribution:** stereo-conjugate direct self-motion: two eye-specific temporal pose estimates, one shared head, one known extrinsic, and a four-view consistency objective that anchors translation to the stereo rig.
- **Components removed:** current LAS2-S disparity as a pose teacher; learned uncertainty; cycle loss from the main objective; DINO; surface/task adaptation; Flex; a learned gate; EndoDAV position/appearance/transform branches.
- **Why this is the smallest adequate route:** the feature extractor, disparities, metric memory, renderer, and fallback already exist. Only a compact shared pose head is added. Reliability comes from the disagreement of two physically conjugate pose measurements, not from another network.

## Changes Made

1. Replaced the left-only RGB-D PoseNet with a **shared two-eye pose head** and stereo-conjugacy constraint.
2. Replaced LAS2-L/LAS2-S mixed teachers with frozen LAS2-L disparity at both training times.
3. Reused the exact 1/4-resolution FasterNet feature already computed by LAS2; removed DINO and extra feature inference.
4. Removed LAS2-S disparity from the deployment gate to avoid circular agreement with the fallback.
5. Added a mandatory loss-scale and pose-recovery falsification audit before PoseNet training.
6. Predeclared oracle-gap closure and coverage floors.
7. Deleted the Flex/SCARED task-direction concept.

## Revised Proposal

# Research Proposal: Stereo-Conjugate Motion Memory (SC-MM)

## Problem Anchor

- **Bottom-line problem:** Build a high-accuracy, real-time, metric stereo-video depth estimator for endoscopy that improves spatial disparity accuracy and temporal stability over strong pretrained stereo baselines on held-out SCARED videos.
- **Must-solve bottleneck:** The current KMM gain depends on framewise robot kinematics. A deployable method must infer the anchor-to-current camera motion from the rectified stereo video itself, without consuming robot pose, encoder readings, optical flow, or test-time optimization.
- **Non-goals:** We do not claim that absolute metric scale can be recovered from uncalibrated images alone; the fixed intrinsics and baseline required to rectify a stereo rig and convert disparity to millimetres remain rig metadata. We do not build a second monocular-depth system, and we do not treat two datasets as evidence for a universal cross-device task-vector theory.
- **Constraints:** Reuse strong pretrained stereo modules; at most one new trainable pose component; real-time deployment; train on SCARED datasets1--5, select on datasets6--7, and reserve datasets8--9 for final evaluation. FlexEndoStereo cannot support video-motion learning because it is static and is not part of the primary mechanism claim.
- **Success condition:** On datasets6--7, a pose inferred only from stereo video must retain a substantial fraction of oracle-kinematic KMM's gain over the per-frame stereo baseline, improve at least two of EPE/Bad2/metric-MAE/DTCE, and fail safely through a deterministic confidence gate. Only after this gate passes is the frozen method evaluated once on datasets8--9.

## Technical Gap

EndoDAV proves that an endoscopic RGB pair contains useful rotation and translation-direction information, but its released pose has arbitrary monocular translation scale and its learned intrinsics do not transfer accurately to our rectified rig. A left-only metric-depth loss fixes the numerical depth gauge but can inherit the scale/shape bias of its frozen depth teacher. Standard learned RGB-D odometry is therefore not a sufficient novelty or identifiability argument.

A rectified stereo video supplies a stronger structure. The left and right cameras undergo the same physical rig motion expressed in conjugate coordinate frames. If (E=T_{R\leftarrow L}) is the fixed left-to-right extrinsic, their temporal motions obey

\[
T_{R,t\leftarrow R,0}=E\,T_{L,t\leftarrow L,0}\,E^{-1}.
\]

This relationship creates two independent visual estimates of one motion and ties translation to the known stereo baseline. It also produces a pose-reliability signal without using the current disparity output or another learned gate.

## Method Thesis

**One shared temporal pose head is applied independently to the left and right video streams; fixed stereo conjugacy and four-view reprojection force both estimates to describe one metric rig motion, while their disagreement determines whether metric memory is trusted.**

The claim is not that conjugacy is new group theory. The mechanism claim is that explicitly enforcing and exploiting this closed stereo-temporal graph removes the monocular pose gauge and gives endoscopic metric memory an input-only reliability test that a left-RGB-D regressor lacks.

## Contribution Focus

- **Dominant contribution:** stereo-conjugate direct motion for telemetry-free metric memory.
- **Safety machinery:** deterministic conjugacy/four-view support filtering; not claimed as a second contribution.
- **Explicit non-contributions:** task arithmetic, cross-device directions, calibration prediction, monocular depth, optical flow, deformable transport, or a new stereo backbone.

## Proposed Method

### Frozen/Reused Components

- LAS2's shared FasterNet 1/4-resolution feature (F(I)), channel-normalized and stop-gradient.
- Frozen LAS2-L disparity at anchor and current frames as the **offline training teacher**.
- Frozen LAS2-L anchor and LAS2-S current predictions at deployment.
- Fixed (K), baseline (B), stereo extrinsic (E), metric lift, z-buffer, and fallback fusion.

LAS2-S/L use the same FasterNet feature extractor, so anchor features can be cached once and current features are already produced by the deployed current branch. No DINO or second feature backbone is executed.

### Single New Component

A compact shared pose head (P_\phi) consumes a temporal correlation of two 1/4-resolution FasterNet feature maps and outputs a six-dimensional twist. Translation is parameterized in baseline units for conditioning:

\[
\boldsymbol\xi=[\boldsymbol\omega,\mathbf v],\qquad
\mathbf t=B\mathbf v.
\]

The same weights are applied to both eyes:

\[
T_L=\exp P_\phi(F_0^L,F_t^L),\qquad
T_R=\exp P_\phi(F_0^R,F_t^R).
\]

The right estimate is expressed in the left coordinate frame,

\[
\widetilde T_L=E^{-1}T_RE.
\]

At inference, the output pose is the midpoint in the Lie algebra,

\[
T^*=\exp\left(\tfrac12[\log T_L+\log \widetilde T_L]\right),
\]

provided their conjugacy residual is below a development-selected threshold. No uncertainty head is learned.

### Stereo-Conjugate Four-View Objective

Training samples anchor/current offsets using a short-to-long curriculum. Frozen LAS2-L disparities at both times are converted with the fixed (K,B). Let anchor points be (X_0^L). A single physical motion must explain four observations:

1. (L_0\to L_t) through (T_L);
2. (R_0\to R_t) through (T_R);
3. (L_0\to R_t) through (ET_L);
4. (R_0\to L_t) through (E^{-1}T_R).

All comparisons use the same frozen 1/4 LAS2 feature and a fixed Charbonnier penalty after channel normalization. Visibility masks are stop-gradient z-buffer masks computed from teacher geometry. Each pair must retain at least 40% of the teacher-visible support; otherwise the sample is skipped rather than allowed to shrink its own loss domain.

The main losses are:

\[
\mathcal L_{4v}=\sum_{p\in\{LL,RR,LR,RL\}}
\operatorname{trim}_{80\%}\rho(F_{p,warp}-F_{p,target}),
\]

\[
\mathcal L_{conj}=\left\|
\begin{bmatrix}
\log R(T_L^{-1}\widetilde T_L)\\
\left(t(T_L^{-1}\widetilde T_L)/B\right)
\end{bmatrix}
\right\|_1,
\]

and a left-view teacher-depth diagnostic loss,

\[
\mathcal L_z=\operatorname{trim}_{80\%}
\left|\log z_{0\to t}^{L}-\log z_t^{L,\mathrm{teacher}}\right|.
\]

The optimized objective is

\[
\mathcal L=\mathcal L_{4v}+\lambda_{conj}\mathcal L_{conj}
+\lambda_z\mathcal L_z.
\]

The causal novelty test is left-only (\mathcal L_{LL}+\mathcal L_z) versus the full stereo-conjugate objective with the same pose head, features, teacher, data, and optimization. If the full graph does not improve metric translation and downstream oracle-gap closure, the mechanism claim is rejected.

### Deployment Reliability Without Fallback Circularity

The current LAS2-S disparity is never used to decide whether memory is correct. Reliability uses only signals independent of its disparity output:

- global conjugacy residual (r_T=\|\log(T_L^{-1}E^{-1}T_RE)\|);
- current left/right feature residuals after transporting the anchor point through (T^*) and (ET^*);
- z-buffer visibility.

The accepted support is

\[
\Omega_t^{SC}=\Omega_{visible}\cap
\{r_T<\tau_T\}\cap\{r_{F,L}<\tau_L\}\cap\{r_{F,R}<\tau_R\}.
\]

KMM supplies disparity only on (\Omega_t^{SC}); LAS2-S supplies every other pixel. A clip is considered a method failure if accepted support falls below the predeclared coverage floor, even if fallback protects aggregate EPE.

### Mandatory Pre-Training Falsification Audit

PoseNet training is forbidden until the objective passes this audit on predeclared datasets6--7 pairs at offsets 1, 6, and 19:

1. Fix ground-truth rotation and translation direction for diagnosis only.
2. Sweep translation scale (\alpha\in[0,2]) for (T(\alpha)).
3. Plot left-only, four-view, conjugacy, and full losses.
4. Require the full loss minimum to lie in (\alpha\in[0.8,1.2]), be closer to 1 than the left-only minimum, and retain at least 40% visible support.
5. Optimize six-dimensional pose from identity using left-only and full objectives; require the full objective to improve rotation, translation direction, and translation scale.
6. Compare against calibrated feature/depth direct registration using the same teacher. This is the closest-mechanism baseline.

Failure stops the route before network training. This audit uses robot poses only as held-out coordinates for testing the loss landscape, not as optimization labels.

### Training Protocol

1. Train the shared pose head on datasets1--5; stereo networks remain frozen.
2. Begin with offsets 1--3, then expand to 1--9 and 1--19 only after the validation loss/coverage remains stable.
3. Select one feature threshold set and loss weights on dataset6; use dataset7 as untouched development confirmation.
4. Run seed 0 only until EPE and DTCE each close at least 30% of the oracle-pose KMM gap on dataset7.
5. Freeze the full method before any datasets8--9 access.

## Novelty and Elegance Argument

The closest baseline is learned or optimized RGB-D registration. SC-MM adds a stereo-specific closed graph: two independently inferred temporal motions are physically tied by the fixed stereo extrinsic and jointly tested in four views. The known baseline enters both pose parameterization and cross-view reprojection, which is unavailable to monocular EndoDAV. Unlike SAV, SC-MM does infer pose internally, but consumes no pose at deployment and preserves calibrated metric memory. The experiment must show that the stereo-conjugate constraint, not merely PoseNet capacity, causally recovers metric motion and depth gain.

The Flex/SCARED direction concept is deleted. A single SCARED training protocol isolates the actual mechanism.

## Claim-Driven Validation

### Claim 1: Stereo conjugacy recovers usable metric self-motion

- **Baselines:** identity, EndoDAV zero-shot, left-only learned RGB-D pose, calibrated direct registration, full SC pose, oracle robot pose.
- **Controlled inputs:** identical frozen LAS2-L training teacher and identical LAS2 anchor/current deployment predictions.
- **Metrics:** rotation error, translation-direction error, translation-scale ratio, direct reprojection error, pose latency.
- **Pass:** full SC improves all pose components over left-only and direct registration or matches direct registration at substantially lower runtime.

### Claim 2: Predicted motion recovers nontrivial oracle KMM gain

For lower-is-better metric (m), report

\[
G_m=\frac{m_{base}-m_{SC}}{m_{base}-m_{oracle}}.
\]

- **Co-primary metrics:** EPE and DTCE.
- **Seed-0 gate:** at least 30% oracle-gap closure on both on dataset7; no majority of negative-transfer clips.
- **Coverage:** median accepted support at least 50% of oracle-visible support and per-clip 10th percentile at least 25%.
- **Required plots:** full-image error, accepted/rejected error, risk-coverage, gain versus offset, and LAS2-S-error-stratified correction. The gate must accept pixels where memory corrects LAS2-S errors, not merely pixels where both agree.

SAV is reported later as a native system reference with its own resolution, horizon, compute, and input accounting. It is not used in the causal pose ablation.

## Compute and Stop Rules

- **Audit:** less than one GPU-day; four parallel jobs cover left-only, four-view, full, and direct-registration objectives.
- **Seed-0 pose training:** 2--4 GPU-days if and only if the audit passes.
- **Stop:** reject the route if the loss-scale audit fails, dataset7 oracle-gap closure is below 30% on either co-primary metric, accepted coverage is below the floor, or the full stereo-conjugate loss does not beat the left-only loss.
