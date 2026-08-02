# Round 1 Review

<details open>
<summary>Full raw reviewer response</summary>

## Summary Assessment

This proposal preserves the problem anchor better than most pose-augmented video-depth proposals. It correctly distinguishes framewise robot telemetry from fixed stereo calibration, retains calibrated disparity as the final quantity, limits the trainable addition to one pose network, and respects the SCARED split protocol.

The central scientific claim is nevertheless overstated. Frozen calibrated stereo depths remove the learned monocular scale gauge, but they do not guarantee physically correct metric translation. They identify translation only in the coordinate system induced by the frozen depth predictions. If those predictions share a multiplicative bias, the loss is minimized near the correspondingly scaled translation; if LAS2-L and LAS2-S have different biases, no single rigid transform exactly satisfies both point clouds and the pose network can absorb their disagreement.

The other major concern is circularity. Current LAS2-S depth supervises pose, validates transported anchor depth, determines gate acceptance, and supplies the fallback output. This can reward poses that reproduce the current predictor's errors and a gate that accepts only easy, already-agreeing pixels. The proposal currently lacks a coverage-constrained test demonstrating that memory actually corrects current-frame errors rather than selectively agreeing with them.

Finally, the closest mechanism is calibrated RGB-D direct registration or learned RGB-D odometry, not SAV and not merely EndoDAV. A PoseNet amortizing feature/depth alignment, followed by consistency-gated map fusion, is presently an incremental integration. Direct anchor prediction and the endoscopic application are useful design choices, but they do not yet establish a top-venue mechanism-level contribution.

## Scores

| Criterion | Score | Weight |
|---|---:|---:|
| Problem Fidelity | 8/10 | 15% |
| Method Specificity | 6/10 | 25% |
| Contribution Quality | 5/10 | 25% |
| Frontier Leverage | 6/10 | 15% |
| Feasibility | 5/10 | 10% |
| Validation Focus | 6/10 | 5% |
| Venue Readiness | 4/10 | 5% |

**Weighted overall score: 5.85/10, rounded to 5.9/10.**

### Problem Fidelity — 8/10

The proposal is precise that telemetry-free does not mean calibration-free. Direct anchor-to-current motion is aligned with the existing 20-frame memory rather than introducing an unrelated temporal model. The remaining drift risk is that this can become a pose-estimation paper whose internal residual improves without downstream stereo correction. The ultimate success criterion must remain oracle-gap closure in depth and temporal metrics.

### Method Specificity — 6/10

Several choices remain unresolved: LAS2 versus DINO features, optional depth inputs, the feature layer and resolution, exact trimming and visibility rules, and normalization between rotational and metric translation terms. The predicted log uncertainty is unused. Pose-dependent masks risk reducing the optimization domain when pose is poor.

Required fixes: use one LAS2 feature level; remove unused uncertainty; use LAS2-L at both training times as the offline depth teacher and retain LAS2-S only as the deployed current branch; stop gradients through masks; fix trimming and minimum valid fractions; normalize translation by baseline or median anchor depth; make depth-channel input an ablation.

### Contribution Quality — 5/10

The dominant mechanism is currently standard learned RGB-D registration. The gate is standard consistency-filtered map fusion. EndoDAV is the closest endoscopic context but not the closest geometric mechanism; SAV is a task comparator rather than a pose-method comparator.

The reviewer requests a genuinely stereo-specific pose constraint without another trainable module: predict a left-camera transform, derive the right-camera relation through known left-right extrinsics, and require the same motion to explain both left and right temporal reprojection plus symmetric 3-D consistency. This must be causally compared with an otherwise identical left-RGB-D objective. The rigid gate should be safety machinery, not a second contribution.

### Frontier Leverage — 6/10

Commit to one feature source and reuse already-computed stereo features. Cache the strongest frozen stereo prediction and features at both training frames. Run only one initialization comparison: EndoDAV versus ordinary pretrained initialization.

### Feasibility — 5/10

Direct 0-to-t regression over offsets to 19 is high risk under deformation and specularity. Before training, audit the objective using robot pose only for evaluation. If the objective has the right metric minimum, train with a short-to-long curriculum and fixed minimum valid support. Measure latency including pose, z-buffer, residuals, and selection.

### Validation Focus — 6/10

Predeclare oracle-gap closure

\[
G_m=\frac{m_{baseline}-m_{pred-pose}}{m_{baseline}-m_{oracle-pose}}.
\]

Make EPE and DTCE co-primary, require at least 30% oracle-gap closure on both before expansion, require median accepted coverage at least 50% of oracle-visible support, report risk-coverage and negative-transfer clips, and make the causal pose comparison with identical anchor/current predictions. SAV is only an external system reference with native compute and input accounting.

### Venue Readiness — 4/10

Three facts are required before a top-venue claim: the proposed loss has a minimum near true translation scale; the metric term causally improves scale and downstream gap closure; and the gate preserves broad support while correcting errors the current branch makes. Add one closest-mechanism calibrated feature/depth registration baseline.

## Metric Translation Identifiability

The numerical monocular gauge is removed, but physical metric correctness is conditional. With exact calibrated anchor depth, correct associations, a rigid nondegenerate scene, and adequate visibility, fixed metric 3-D points make translation observable as in PnP/RGB-D registration. With biased predicted depth, the fixed gauge can itself be biased. If both depth maps are scaled by a common factor, translation follows that factor; if two teachers disagree, the pose absorbs disagreement. Cycle consistency does not identify scale and admits identity.

## Closest Mechanism

The closest mechanism is calibrated RGB-D direct visual odometry or feature-metric RGB-D registration amortized by a pose regressor, followed by consistency-filtered map fusion. As written, replacing robot transform with a ResNet18 trained through reprojection/depth/cycle is useful integration but not non-incremental.

## Smallest Falsification Experiment

Before PoseNet training, use about 50 predeclared development pairs at offsets 1, 6, and 19. Freeze depths/features, fix rotation and translation direction to robot-pose values for diagnosis, sweep translation magnitude from zero to twice ground truth, and plot feature-only and feature-plus-depth losses. Repeat with L/S and L/L teachers. Then optimize only six-dimensional pose from identity. Falsify if the metric term does not move the minimum toward unit scale, the minimum is broad/biased, identity optimization fails, recovery needs rejection of most pixels, or L/S disagreement biases the minimum.

## Gate Audit

Acceptance based on agreement with LAS2-S risks rejecting correct memory exactly where LAS2-S is wrong. Required analysis: partition pixels by LAS2-S GT error; determine whether accepted memory corrects those errors; plot improvement versus coverage; compare at matched coverage; report clip/offset coverage. Tiny gain on tiny support is failure.

## Simplification Opportunities

- Remove pose uncertainty.
- Use one frozen feature source/layer.
- Use LAS2-L at both training times.
- Remove surface adaptation from the first pilot.
- Demote cycle to an ablation.
- Treat the gate as safety machinery.
- Drop DREND, Flex, supervised ceiling, and broad benchmarks until the seed-0 gate passes.
- First causal comparison: LAS2-S, oracle KMM, predicted-pose KMM, and one direct-registration baseline.

## Modernization Opportunities

- Use a symmetric calibrated four-view constraint with right pose derived through known stereo extrinsics.
- Reuse stereo encoder features.
- Train from a consistent high-quality frozen teacher at both times.
- Replace vague support-adjusted gain with oracle-gap closure and risk-coverage analysis.

## Flex/SCARED Task-Direction Decision

**Delete the task-direction concept.** Flex may remain ordinary static stereo pretraining or a delayed external control only after telemetry-free pose succeeds. There should be no device-vector or general cross-device interpretation.

## Drift Warning

Do not slide from telemetry-free to pose-free; do not equate stereo-derived units with verified physical accuracy; do not claim superiority over SAV from unmatched components; and do not let the gate, surface adapter, Flex, appearance handling, or extra datasets become parallel stories.

## Verdict

**RETHINK.** The route deserves a very small falsification pilot, but identifiability, independence from current-predictor errors, non-vacuous coverage, and novelty beyond learned RGB-D odometry are not yet established.

</details>
