# Research Proposal: Posterior-Marginalized Residual Epipolar Geometry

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
  correspondence defect under block-independent validation, then show that
  uncertainty-aware correction of that defect materially improves complete
  frozen stereo inference and survives causal controls.

## Technical Gap

Existing online rectification already estimates relative rotation or rectifying
homographies from learned/sparse matches. The untested endoscopic failure is
more specific: low-texture deforming tissue may make any single-frame
rectification estimate poorly conditioned, while the physical rig error is
shared across a sequence. A point estimate either applies an unreliable warp or
falls back to an exactly horizontal search.

The candidate thesis is therefore not "online self-calibration." It is:

> Maintain a causal posterior over a physically constrained residual
> rectification transform and marginalize this uncertainty inside stereo
> correlation; temporal evidence contracts the posterior and correspondingly
> narrows the epipolar support.

This is only worth implementing if a descriptor-independent, block-stable
residual is first measured and an oracle physical correction improves complete
frozen SAV.

## Complexity Budget

- Reused: released SAV, its exact fused features, calibrated projection matrix,
  robust least-squares/RANSAC primitives, and preferably a mature frozen matcher
  if the measurement gate passes.
- New potential component: a low-dimensional posterior update and
  posterior-marginalized AAPC lookup.
- Explicitly excluded: a new video backbone, dense free-form warp, learned
  output correction, joint fine-tuning before the oracle gate, and d8/d9 access.

## Phase A: Identifiability Audit

### Fixed Coordinates

- Input canvas: 256 pixels high with aspect-preserving rounded width.
- Image resize: bilinear, `align_corners=False`.
- Disparity resize: valid-weighted bilinear, `align_corners=False`, followed by
  exact horizontal scale.
- SAV fused features: exact released VDA plus fnet tensor at quarter resolution.
- Feature sampling: pixel-center normalized grid with `align_corners=True`.
- All offsets are reported in input pixels and converted once by the exact
  feature/image scale.

These conventions are unit-tested with coordinate ramps before data access.

### Two-Dimensional Evidence Surface

At a valid GT horizontal anchor, evaluate

`S(dx,dy)=cos(F_L(x,y),F_R(x-d+dx,y+dy))`

on `dx in [-4,4]` and `dy in [-3,3]`, both at 0.25-input-pixel spacing. The
vertical profile is fixed as `P(dy)=max_dx S(dx,dy)`; horizontal error is thus a
nuisance rather than a fixed quantity. No probabilistic NLL is reported in
Phase A, avoiding an arbitrary temperature.

Repeat the audit with an independent, non-learned 9x9 ZNCC descriptor computed
from grayscale gradient magnitude. A physical signal requires the SAV and ZNCC
vertical profiles to imply the same field direction and magnitude.

### Physical Parameterization

Do not fit an empirical vertical polynomial. Let `K=P1[:3,:3]` and parameterize
a small residual right-camera rotation `R(omega)=Exp([omega]_x)`. It induces the
legal image homography

`H(omega)=K R(omega) K^{-1}`.

For a right-image coordinate `q`, the predicted residual is the displacement
between `q` and the inhomogeneous projection of `H(omega)q`. Horizontal
displacement is retained rather than discarded. Fit the three rotation
parameters with a fixed Huber M-estimator to the descriptor profile peaks.
Translation/intrinsics are held fixed because they are not identifiable from
this small gate without broader structure.

This tests a residual-rotation explanation only. It does not claim to diagnose
all calibration or optical distortions.

### Synthetic Recovery and False-Positive Gate

Before real measurements:

1. Identity: process unmodified pairs through the complete sampler. The fitted
   median field must be below 0.10 input pixel and must change horizontal
   candidate top-1 by less than 0.5 points.
2. Injection: warp the right image/features with known rotations producing
   median vertical displacements of 0.25, 0.5, and 1.0 pixels in both signs.
3. Recovery: estimated rotation sign must be correct, field RMSE must be below
   20% of injected median magnitude plus 0.05 pixel, and corrected candidate
   gain must retain at least 80% of the known inverse-warp oracle gain.
4. Swap: swapping left/right and applying the analytically transformed inverse
   rotation must recover the expected sign and coordinate transform.

Failure closes the diagnostic as non-identifiable.

### Block-Independent Real Protocol

Use only `d1_k1`, `d2_k1`, and `d5_k2`. Define four non-overlapping ten-frame
blocks `[0,10)`, `[20,30)`, `[40,50)`, and `[60,70)`. Each block is an
independent cluster; the ten-frame gaps reduce near-duplicate leakage.

For every ordered pair of distinct blocks in the same sequence, fit on the
source block and evaluate on the target block. Report sequence macro means and
a sequence-by-block cluster bootstrap. Never report pixel-level significance.

Exclude a fixed four-feature-pixel image boundary, invalid disparity, the top
10% disparity-gradient boundary band, and the bottom 20% profile-margin pixels.
Report excluded boundary and low-confidence strata separately. Report all four
frame-index blocks separately as a GT-age proxy; advancement requires no
monotonic increase of fitted field magnitude with frame index.

### Controls

- zero rotation;
- sign-inverted rotation;
- rotation fit by SAV but evaluated by independent ZNCC, and vice versa;
- source-block rotations shuffled within the same sequence;
- rotations transferred across sequences;
- unconstrained per-frame rotation as an inadmissible capacity upper bound.

### Measurement Gate

Advance only if all conditions hold:

1. Synthetic recovery and false-positive gates all pass.
2. SAV-fit and ZNCC-fit fields agree with grid RMSE at most 0.25 pixel and
   signed field correlation at least 0.8 in every sequence.
3. Cross-block transfer improves GT horizontal candidate top-1 by at least
   3 points and pairwise accuracy by at least 2 points in every sequence and
   both descriptor directions.
4. The fitted field magnitude exceeds twice its cluster-bootstrap uncertainty
   and does not track the frame-index/GT-age proxy.
5. Sign, within-sequence shuffled, and cross-sequence controls retain at most
   20% of the primary gain.
6. At least three of four fixed confidence/texture strata improve.

Any failure closes the direction without field-family or threshold sweeps.

## Phase B: Complete Frozen-SAV Oracle Gate

Only after Phase A passes, add the known fitted physical homography to all three
frozen AAPC sampling scales. No model parameter changes. Fit on one causal
source block and run complete frozen SAV on a later target block.

Advance only if EPE improves by at least 0.04 pixel and 3%, Bad2 improves, and
all three sequences improve. Compare against:

- zero correction;
- point-estimate correction;
- a compute-matched vertical strip centered at zero;
- sign-inverted and source-block-shuffled corrections.

The posterior method is not implemented at this stage; this gate only proves
that residual geometry has enough downstream headroom.

## Phase C: Minimum No-GT Causal Estimator

Only after the oracle gate:

1. Use the first ten frames as a causal prefix.
2. Obtain local two-dimensional match posteriors centered on the frozen SAV
   disparity, using a fixed horizontal nuisance range of +/-8 input pixels.
3. Retain matches passing mutual left/right consistency below 1 pixel, profile
   margin above the Phase-A fixed threshold, image-boundary validity, and
   forward/backward homography residual below 1 pixel.
4. Initialize rotation at zero and run five fixed Huber Gauss-Newton iterations.
5. Approximate the rotation posterior with the inverse robust Gauss-Newton
   Hessian; reject it if the Hessian condition number exceeds `1e6` or the
   predicted median vertical displacement has standard deviation above
   0.25 pixel.
6. Freeze the posterior for all suffix frames. On rejection, use exactly the
   zero field.

The no-GT point estimator must recover at least 70% of the oracle EPE gain on
all three sequences before posterior marginalization is considered.

## Phase D: Candidate Novel Mechanism

For each AAPC candidate coordinate `q(d)`, replace a single lookup with

`C_bar(x,d)=log E_{omega~p(omega|prefix)} exp C(x,H(omega)q(d))`.

Use a fixed sigma-point rule over the three-dimensional rotation posterior.
As prefix evidence accumulates, the posterior covariance contracts and the
effective epipolar strip narrows. This differs from existing point-homography
rectification by propagating calibration uncertainty into the stereo evidence
rather than discarding it.

The decisive ablation is posterior marginalization versus the same posterior
mean used as a point correction, with identical matches, prefix, and SAV
weights. The posterior mechanism must add at least half of the total gain over
the point estimator; otherwise the novelty claim collapses to established
online rectification and the direction closes.

## Claim Limits

Even a successful Phase A is only evidence of a frozen-descriptor residual.
Even a successful oracle gate is only evidence that physical residual rotation
matters. A doctoral claim requires the no-GT estimator, posterior-vs-point
necessity, multiple physical sequences/sessions, full stereo metrics, and
eventual multi-seed confirmation. Until those pass, no self-calibration or
endoscope-specific theory claim is made.
