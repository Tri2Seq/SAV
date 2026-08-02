# Research Proposal: Telemetry-Free Stereo Metric Memory for Endoscopic Video

## Problem Anchor

- **Bottom-line problem:** Build a high-accuracy, real-time, metric stereo-video depth estimator for endoscopy that improves spatial disparity accuracy and temporal stability over strong pretrained stereo baselines on held-out SCARED videos.
- **Must-solve bottleneck:** The current KMM gain depends on framewise robot kinematics. A deployable method must infer the anchor-to-current camera motion from the rectified stereo video itself, without consuming robot pose, encoder readings, optical flow, or test-time optimization.
- **Non-goals:** We do not claim that absolute metric scale can be recovered from uncalibrated images alone; the fixed intrinsics and baseline required to rectify a stereo rig and convert disparity to millimetres remain rig metadata. We do not build a second monocular-depth system, and we do not treat two datasets as evidence for a universal cross-device task-vector theory.
- **Constraints:** Reuse strong pretrained stereo modules; at most one new trainable pose component; real-time deployment; train on SCARED datasets1--5, select on datasets6--7, and reserve datasets8--9 for final evaluation. FlexEndoStereo cannot support video-motion learning because it is static and is not part of the primary mechanism claim.
- **Success condition:** On datasets6--7, a pose inferred only from stereo video must retain a substantial fraction of oracle-kinematic KMM's gain over the per-frame stereo baseline, improve at least two of EPE/Bad2/metric-MAE/DTCE, and fail safely through a deterministic confidence gate. Only after this gate passes is the frozen method evaluated once on datasets8--9.

## Technical Gap

SAV estimates temporally coherent **disparity** from rectified stereo video without camera pose. That is a valid advantage over the current ST-AKMM deployment path. It does not, however, remove the static calibration required to convert any disparity into metric depth. The avoidable dependency in ST-AKMM is the framewise transform (T_{t\leftarrow0}), currently read from SCARED robot kinematics.

EndoDAV demonstrates that adjacent-frame RGB can drive a ResNet18 pose encoder/decoder and an optional intrinsics head through differentiable image reconstruction. Directly transplanting it is insufficient for three reasons. First, its monocular pose/depth pair is scale-ambiguous, whereas KMM needs translation in the same physical unit as the metric point cloud. Second, raw photometric reconstruction is fragile under endoscopic specularity and light-source motion; EndoDAV therefore needs learned appearance-flow and transform branches. Third, its pairwise adjacent-frame pose is composed over time, while KMM deliberately renders each frame directly from the anchor to avoid recursive drift.

The missing mechanism is therefore not a generic PoseNet. It is a **direct, metric, anchor-to-current self-motion estimator whose scale is identified by stereo depth and whose validity is checked by the same 3-D transport it enables**.

## Method Thesis

- **One-sentence thesis:** Fixed-rig stereo depth makes translation scale observable, so an endoscopy-specific direct pose head can learn metric anchor-to-current (SE(3)) from unlabeled stereo video and replace robot telemetry while a geometric inlier gate limits memory use to rigidly explainable pixels.
- **Why this is the smallest adequate intervention:** The existing large anchor, small current branch, metric lift, z-buffer, and support fusion remain unchanged; only the source of (T_{t\leftarrow0}) changes. One pose network is trained, and confidence is computed analytically from transport residuals rather than by another learned module.
- **Why this route is timely:** It reuses pretrained depth and visual features as frozen geometric teachers instead of training a full video model from scratch, but the new mechanism is dictated by metric observability rather than by attaching a foundation-model buzzword.

## Contribution Focus

- **Dominant contribution:** Stereo-identified self-motion for telemetry-free metric video memory: direct anchor-to-current metric pose, self-supervised by frozen stereo geometry and illumination-robust feature reprojection.
- **Supporting contribution:** A deterministic rigid-inlier/support gate that makes memory conditional on whether predicted motion explains the current stereo geometry.
- **Explicit non-contributions:** No universal cross-device task-vector claim; no claim of calibration-free metric depth; no new stereo backbone; no new monocular relative-depth branch; no learned router.

## Proposed Method

### Complexity Budget

- **Frozen/reused:** pretrained LAS2-L anchor model, LAS2-S current model, stereo rig intrinsics/baseline, metric lift, four-neighbour splat, z-buffer, and current fallback. A single SCARED surface adapter may improve anchor quality, but it is a supporting implementation choice trained only on datasets1--5, not a paper-level task-arithmetic contribution.
- **New trainable component:** one direct pose network (P_\phi), initialized from EndoDAV's released ResNet18 pose encoder/decoder when compatible.
- **Frozen training teachers:** LAS2 metric disparities and frozen LAS2 or DINO image features for illumination-robust residuals.
- **Intentionally excluded:** EndoDAV's separate position, transform, and appearance-flow networks; recurrent pose composition; an additional learned confidence head; Flex/SCARED task-vector composition.

### System Overview

```text
anchor stereo (I0L,I0R) ── LAS2-L ── d0A ── metric point cloud M0 ───────┐
          │                                                              │
          └──────────────┐                                               │
                         ├─ direct pose Pφ(I0L,ItL[,d0A,dtC]) ─ Tt<-0 ─ warp/z-buffer
current stereo (ItL,ItR) ┴─ LAS2-S ── dtC ───────────────────────────────┤
                                                                         ↓
                               rigid-inlier residual + visible support Ωt
                                                                         ↓
                              KMM on reliable support; dtC everywhere else
```

The inference API receives only rectified stereo frames and the rig's fixed (K,B). It receives no robot pose or other framewise auxiliary signal.

### Core Mechanism: Stereo-Identified Direct Self-Motion

For an anchor disparity (d_0^A), fixed stereo calibration gives metric depth and points,

\[
z_0(\mathbf u)=\frac{f_xB}{d_0^A(\mathbf u)},\qquad
\mathbf X_0(\mathbf u)=z_0(\mathbf u)K^{-1}\bar{\mathbf u}.
\]

The pose head receives the anchor/current left images at an offset sampled from (1\ldots19) and predicts a twist and log uncertainty,

\[
(\boldsymbol\xi_{0t},s_{0t})=P_\phi(I_0^L,I_t^L,d_0^A,d_t^C),\qquad
\widehat T_{t\leftarrow0}=\exp(\boldsymbol\xi_{0t}^{\wedge}).
\]

Depth maps are input as stop-gradient metric geometry, not as trainable targets. Direct anchor-to-current prediction matches the 20-frame memory block and avoids multiplying adjacent-pose errors.

Training uses three self-supervised constraints on datasets1--5:

1. **Illumination-robust feature reprojection.** Transform (\mathbf X_0), project into frame (t), and compare frozen, channel-normalized LAS2/DINO features rather than raw RGB. A Charbonnier penalty is evaluated only at mutually visible pixels after z-buffering. This targets camera motion while reducing sensitivity to specular intensity changes.
2. **Metric stereo-depth agreement.** At the projected coordinate, compare transformed anchor depth (z_{0\to t}) with stop-gradient current stereo depth (z_t^C=f_xB/d_t^C), using a trimmed log-depth loss. The metric depths identify translation scale, which monocular EndoDAV cannot determine by itself.
3. **Bidirectional (SE(3)) cycle.** Predict both directions and penalize (\|\log(\widehat T_{0\leftarrow t}\widehat T_{t\leftarrow0})\|_1). This constrains motion without framewise labels.

The total loss is

\[
\mathcal L_{pose}=\mathcal L_{feat}+\lambda_z\mathcal L_{metric-z}
+\lambda_c\mathcal L_{cycle}.
\]

SCARED pose annotations are used only to report pose accuracy and to define an oracle-KMM upper bound, never to optimize (P_\phi). A supervised-pose pilot may be run only as a feasibility ceiling; it is not the claimed method.

### Deterministic Rigid-Inlier Gate

Endoscopic tissue can deform, tools can move, and pose can be uncertain. At inference, transported anchor pixels are accepted only when all of the following hold: they survive the z-buffer, their normalized feature residual is below a validation-selected threshold, and transported metric depth agrees with current stereo depth within a relative tolerance. The accepted set is

\[
\Omega_t^{R}=\{\mathbf v:\text{visible}\}\cap
\{r_f(\mathbf v)<\tau_f\}\cap
\{r_z(\mathbf v)<\tau_z\}.
\]

The output is

\[
\hat d_t(\mathbf v)=
\begin{cases}
d_t^M(\mathbf v),&\mathbf v\in\Omega_t^R,\\
d_t^C(\mathbf v),&\text{otherwise}.
\end{cases}
\]

No learned router is required. If pose or rigidity is poor, support contracts and the system reduces to the per-frame baseline rather than propagating a bad anchor.

### Training Plan

1. **Checkpoint initialization:** load the released EndoDAV pose encoder/decoder; replace or extend its input stem for optional stereo-depth channels while preserving pretrained RGB weights. Keep the stereo networks frozen.
2. **Seed-0 gate:** train on SCARED datasets1--5 using anchor/current offsets (1\ldots19), with stronger sampling of offsets 6--19 because this is where adjacent composition is weakest. Use only one seed until a positive datasets6--7 result exists.
3. **Validation selection:** select loss weights, gate thresholds, and whether disparity channels help using datasets6--7 only. Do not refit on datasets6--7.
4. **Frozen final run:** lock all choices and evaluate once on datasets8--9. DREND is an external generalization target only if it provides temporally ordered stereo and sufficient rig metadata for metric evaluation.

### Failure Modes and Diagnostics

- **Pose translation remains scale-biased:** measure scale ratio against held-out SCARED pose only for diagnosis; compare feature-only versus metric-depth supervision. If metric-depth loss does not correct scale, the mechanism fails its central claim.
- **Nonrigid tissue dominates:** report accepted support fraction and performance inside/outside the rigid gate. The fallback prevents systematic degradation but a tiny support would make the method vacuous.
- **Current stereo errors corrupt pose supervision:** use mutual consistency between LAS2-L/LAS2-S depths and robust trimming; run an oracle-GT-depth pose-training control to quantify the ceiling.
- **Direct long-offset pose is difficult:** compare direct (0\to t) prediction against composed adjacent EndoDAV poses. Do not add a recurrent pose graph unless direct prediction clearly fails and adjacent composition retains useful rotation/translation.
- **Static calibration criticism:** state precisely that (K,B) are fixed rig metadata required by every method that reports millimetres. The method's claim is removal of framewise motion telemetry, not removal of stereo calibration.

## Novelty and Elegance Argument

EndoDAV jointly learns monocular relative depth and adjacent pose to regularize a relative-depth video model. SAV avoids pose and predicts disparity. The proposed method instead uses **metric stereo depth to resolve pose scale**, predicts **direct anchor-to-current** motion for a short memory block, and closes the loop with a **3-D rigid-inlier gate**. Its output remains calibrated disparity/depth, and its pose exists solely to transport metric stereo evidence. This is a focused geometric mechanism rather than a renamed fine-tuning scheme.

Removing the Flex/SCARED task-direction story improves scientific defensibility. Flex may be used as ordinary static stereo pretraining or an external anchor-adaptation control, but two datasets are no longer interpreted as a general parameter-space device taxonomy.

## Claim-Driven Validation Sketch

### Claim 1: Stereo self-motion can replace robot kinematics for metric memory

- **Minimal experiment:** On datasets6--7, compare per-frame LAS2-S, SAV, oracle-kinematic KMM, EndoDAV adjacent-pose KMM, and direct stereo-self-motion KMM under identical anchors/current predictions.
- **Ablations:** EndoDAV initialization only; adjacent versus direct offsets; feature reprojection only; +metric-depth agreement; +cycle.
- **Metrics:** disparity EPE/Bad2, metric depth MAE, DTCE, rotation error, translation-direction error, metric translation error, support fraction, and FPS.
- **Decisive evidence:** predicted-pose KMM improves at least two primary depth metrics over the per-frame baseline on datasets6--7 and retains a meaningful fraction of oracle-KMM's gain without framewise pose input.

### Claim 2: Rigid-inlier gating prevents learned-pose failures from corrupting depth

- **Minimal experiment:** compare ungated predicted-pose transport, visibility-only KMM, and feature+metric-depth rigid gating across all development clips and motion/disparity strata.
- **Metrics:** worst-clip EPE delta, negative-transfer clip count, support-adjusted gain, and errors inside/outside accepted support.
- **Decisive evidence:** the gate reduces negative-transfer clips without collapsing support to a trivial fraction and preserves most of the positive spatial/temporal gain.

## Experiment Handoff Inputs

- **Must-prove claims:** metric scale is actually learned from stereo depth; direct pose is materially better than adjacent composition; the gate is non-vacuous.
- **Must-run ablations:** no metric-depth loss; no feature loss/raw photometric loss; no cycle; no gate; EndoDAV frozen zero-shot; oracle pose.
- **Critical datasets/metrics:** SCARED d1--5 train, d6--7 validation, d8--9 final; EPE, Bad2, metric MAE, DTCE, pose rotation/translation, support, FPS.
- **Highest-risk assumptions:** frozen stereo depths are accurate enough to supervise pose; a single rigid transform explains enough of each 20-frame block; direct long-offset pose can be learned from scarce videos.

## Compute & Timeline Estimate

- **Estimated compute:** 1--2 GPU-days for an EndoDAV zero-shot/supervised-ceiling gate and 3--6 GPU-days for seed-0 self-supervised pose variants; four GPUs can test the four mechanism ablations in parallel after the shared data cache is built.
- **Data cost:** no new labels; SCARED pose is evaluation-only. Static calibration is already part of the stereo dataset.
- **Decision timeline:** reject or retain the route after the datasets6--7 seed-0 gate. Only a positive gate justifies longer training, stability seeds, datasets8--9, and paper rewriting.
