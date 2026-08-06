# Research Proposal: Sequence-Consistent Residual Epipolar Calibration

## Problem Anchor

- Bottom-line problem: obtain a large, defensible accuracy improvement for
  endoscopic stereo video, sufficient for a doctoral thesis under hostile
  review.
- Must-solve bottleneck: the method must improve stereo correspondence rather
  than hide weak results behind generic temporal or theoretical machinery.
- Non-goals: another generic video backbone transplant, output smoothing,
  post-hoc hyperparameter rescue, or a mechanism whose endoscopic premise was
  not measured first.
- Constraints: four GPUs are available; use seed 0 for small pilots; keep d8/d9
  untouched; reuse mature components when they directly solve the measured
  failure; do not expand a failed gate.
- Success condition: first demonstrate a stable, sequence-shared endoscopic
  correspondence defect under disjoint-time validation, then show that the
  smallest correction of that defect materially improves the fixed stereo
  metrics and survives causal controls.

## Technical Gap

SAV assumes that rectification reduces correspondence search to horizontal
scanlines. Endoscopic stereo calibration is performed outside the body, while
the deployed rig experiences close-range optics, thermal/mechanical loading,
scope articulation, and refractive/protective-window effects. If the remaining
vertical correspondence error is a stable low-frequency property of a physical
sequence, an exactly horizontal cost volume discards the true match before the
recurrent estimator can recover it.

This premise is not yet established in SCARED. A learned calibration network
would therefore be premature. The first research object is a falsifiable
measurement: at the ground-truth horizontal correspondence, does frozen stereo
evidence prefer a nonzero vertical offset that is stable across disjoint
temporal halves and useful for horizontal candidate discrimination?

## Method Thesis

- One-sentence thesis: a physical endoscope sequence may contain a shared,
  low-frequency residual epipolar field that can be estimated by temporal
  consensus and inserted into correspondence lookup before disparity
  recurrence.
- Smallest adequate intervention: add a two-dimensional residual field only to
  the right-feature sampling coordinates; do not change the backbone, update
  block, output, or loss unless the measurement gate passes.
- Current status: this is a measurement hypothesis, not yet a method claim.

## Contribution Focus

- Dominant potential contribution: sequence-consensus self-calibration of the
  correspondence geometry for endoscopic stereo video.
- Supporting contribution: an oracle-isolated diagnostic that separates
  residual rectification from horizontal disparity-estimation error.
- Explicit non-contributions: generic optical flow, arbitrary deformable
  correlation, calibration refinement using test ground truth, and larger
  feature capacity.

## Proposed Measurement

### Frozen Evidence

Use the released SAV checkpoint and its exact fused correlation input
(`VDA depth feature + SAV fnet feature`) at quarter resolution. No parameter is
trained. Resize images and disparity exactly as in the registered backbone
pilot.

For each valid pixel with ground-truth disparity `d`, sample the normalized
right feature at

`q(delta) = (x - d, y + delta)`,

where `delta` spans `[-3, 3]` input pixels at 0.25-pixel intervals. The cosine
score distribution over `delta` isolates vertical evidence because the
horizontal coordinate is fixed by ground truth.

### Field Family

Fit one six-parameter quadratic field per sequence:

`delta(x, y) = a0 + a1*x + a2*y + a3*x^2 + a4*x*y + a5*y^2`,

using normalized image coordinates. Estimate coefficients from score
distributions, not hard argmaxes, with fixed ridge regularization. This family
can represent constant offset, small relative rotation, and low-order residual
distortion without an unconstrained dense warp.

### Disjoint-Time Protocol

Use only adaptation-training sequences `d1_k1`, `d2_k1`, and `d5_k2` initially,
20 frames each:

1. Fit the field on even-indexed frames and score odd-indexed frames.
2. Fit independently on odd-indexed frames and score even-indexed frames.
3. Compare the two fitted fields on a fixed 32x24 grid.
4. Only after all training-only gates pass, freeze the estimator/protocol and
   evaluate the existing development cohort `d3_k3`, `d4_k3`, `d5_k1`.
5. Never access d8/d9 during mechanism selection.

Interleaved halves avoid confounding field stability with a monotonic camera
trajectory while remaining disjoint.

### Decisive Metrics

On the held temporal half, compare the fitted field with `delta=0`:

- vertical evidence negative log likelihood at the fitted offset;
- correct-vs-hard-horizontal-negative pairwise accuracy for disparity offsets
  `{-4, -2, -1, 0, 1, 2, 4}` input pixels;
- correct horizontal candidate top-1 accuracy;
- fitted field magnitude and even/odd field agreement.

All metrics are macro-averaged by physical sequence. Pixel counts are
diagnostic only.

### Causal Controls

- Zero field: current rectified assumption.
- Cross-sequence field: apply each fitted field to another sequence.
- Sign-flipped field: preserves magnitude and smoothness but reverses geometry.
- Per-frame fit: upper-capacity diagnostic that tests whether any benefit is
  truly sequence-shared; it is not an admissible method.
- Texture/confidence strata: require the conclusion not to be driven only by a
  tiny set of specular or high-gradient pixels.

## Preregistered Gate

Advance only if all conditions hold on the three training sequences:

1. Even/odd fitted fields have grid correlation at least 0.8 and RMSE at most
   0.25 input pixels.
2. The transferred field improves correct-candidate top-1 by at least 3
   percentage points and pairwise accuracy by at least 2 points on every
   sequence.
3. The vertical-evidence NLL improves on every sequence.
4. Cross-sequence and sign-flipped controls retain at most 20% of the primary
   top-1 gain.
5. At least three of four fixed texture/confidence strata improve.

If any condition fails, close residual epipolar calibration without training a
module or sweeping field families. If the gate passes, the next proposal must
specify how to estimate the same field without ground-truth disparity and must
repeat the causal controls before a four-GPU seed-0 pilot.

## Reviewer-Facing Risks

- SCARED may already be rectified too accurately for a useful signal.
- Frozen SAV features may have vertical invariance that makes subpixel field
  estimation weak; agreement between halves and downstream candidate ranking
  are therefore mandatory.
- A fitted field may capture tissue motion or occlusion rather than calibration;
  sequence transfer, sign flip, interleaved halves, and per-frame diagnostics
  address but do not fully eliminate this risk.
- The quadratic family is classical and is not itself novel. Novelty can only
  arise from a validated endoscopic failure, a deployable self-calibration
  estimator, and material downstream gains.
