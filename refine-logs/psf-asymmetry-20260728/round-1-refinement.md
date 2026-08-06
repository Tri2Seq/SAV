# Research Proposal: One-Sided Frequency Equalization Gate

## Problem Anchor

- Bottom-line problem: obtain a large, defensible accuracy improvement for
  endoscopic stereo video, sufficient for a doctoral thesis under hostile
  review.
- Must-solve bottleneck: improve correspondence evidence with a stable,
  measurable camera-side operation; metrics outrank optical storytelling.
- Non-goals: estimate PSF/MTF from Gaussian actions, train a deblurring network,
  or claim novelty for known frequency equalization.
- Constraints: seed-0 pilot first; d8/d9 untouched; reuse mature equalization if
  the screen passes; no post-failure bank or threshold changes.
- Success condition: a source-only selected complete action transfers to target
  temporal blocks and beats none, shared blur, and wrong-side blur.

## Claim Boundary

The measured claim is only:

> A stable, one-sided, global low-pass action improves endoscopic stereo
> correspondence evidence.

It does not identify optical PSF, MTF, defocus, noise, compression, or aliasing.
A separate raw coherent-frequency diagnostic may support optical consistency,
but no hardware claim follows from this screen alone.

Bradley and Beeler (ICCV 2013) already perform local scale-space signal
equalization, and Chen et al. (CVPR 2022) already handle unknown asymmetric
stereo degradation. A passed screen authorizes direct reuse/comparison of those
ideas; it is not a doctoral contribution.

## Frozen Operator

All filtering occurs after resizing the sRGB image to the 256x320 input canvas:

- data: float32 sRGB in `[0,1]`;
- channels: each RGB channel independently;
- kernel: isotropic Gaussian, normalized to sum one;
- sigma bank: `{0.5,1.0,1.5,2.0}` input pixels;
- radius: `ceil(4*sigma)`, odd size `2*radius+1`;
- padding: OpenCV `BORDER_REFLECT_101`;
- after filtering: remain float32, then use the exact SAV normalization;
- features: always re-extracted from image-domain filtered inputs;
- no feature-domain blur.

The complete ordered action bank is:

1. `none`;
2. `left-0.5`, `left-1.0`, `left-1.5`, `left-2.0`;
3. `right-0.5`, `right-1.0`, `right-1.5`, `right-2.0`.

`none` has no side and sigma zero.

## Frozen Selection

Use `d1_k1`, `d2_k1`, `d5_k2` and blocks
`[0,10)`, `[20,30)`, `[40,50)`, `[60,70)`.

For each target block and selector descriptor:

1. Evaluate every complete action on each of the other three source blocks.
2. Macro-average pairwise accuracy across those three source blocks.
3. Select one complete action from the source macro scores.
4. If scores differ by less than 0.05 percentage point, prefer `none`, then
   smaller sigma, then `left` before `right`.
5. Evaluate the selected action once on the untouched target block using the
   other descriptor.

Pairwise accuracy compares the correct offset independently with all six
nonzero horizontal offsets `{-4,-2,-1,1,2,4}`. Offset zero is never a negative.
Four folds yield four target-block clusters per sequence. The exact same action
must be selected in at least three folds for a stable camera-side result.

## Controls

For a selected non-none action `(side,sigma)`:

- shared: apply `sigma` to both views;
- wrong side: apply `sigma` only to the opposite view;
- none: original pair.

If source selection returns `none`, shared and wrong-side are also defined as
the identity, and that target fold cannot contribute a positive one-sided gate.
No action reassignment control is used because a stable action is invariant to
block reassignment.

Run both `SAV select -> gradient-ZNCC score` and
`gradient-ZNCC select -> SAV score`. All candidate masks, disparity-gradient
exclusions, and offsets are fixed before action selection.

## Synthetic Controls

Construct known-correspondence pairs from a training left image and a 16-pixel
horizontal translation. All injection is on the 256x320 image canvas before
descriptor extraction.

### Asymmetric Blur

Inject Gaussian sigma `1.0` and `2.0` into either one view. The correct
equalization action blurs the opposite, sharper view. Pass if:

- the correct side is selected in both descriptor directions;
- selected sigma is within 0.5 pixel of injected sigma;
- target top-1 improves by at least 3 points and pairwise by at least 2 points;
- wrong-side action retains at most 20% of the correct gain.

### Symmetric Blur

Inject sigma `1.0` and `2.0` into both views. Pass if `none` is selected under
the 0.05-point tie rule or every selected one-sided action changes target top-1
by less than 0.5 point.

### Noise and Aliasing Attribution Controls

- noise: inject zero-mean Gaussian noise with standard deviation `0.02` and
  `0.04` in `[0,1]` into either one view, using seed 0;
- aliasing: downsample either one view by 2 with area interpolation and
  upsample with bilinear interpolation.

These controls do not veto an engineering frequency-equalization effect. They
classify attribution:

- if the main 3/2-point effect gate also passes for noise or aliasing, set
  `optical_attribution=false`;
- only if asymmetric blur passes while all noise/aliasing cases remain below
  1 top-1 point may `optical_consistency=true` be reported.

Neither flag permits a PSF/MTF claim.

## Independent Raw Frequency Diagnostic

At valid GT correspondences, extract 32x32 luminance-gradient patches and
compute block-aggregated cross spectra. Only radial frequency bins with
cross-spectral coherence at least 0.5 are used. Report:

- signed high-frequency log-amplitude ratio between cameras;
- agreement of that sign across target blocks;
- symmetric log-spectrum divergence before and after the selected action.

For `optical_consistency=true`, the selected sharper side must match the raw
high-frequency sign in every sequence, and selected equalization must reduce
coherent spectral divergence in every sequence. This diagnostic is independent
of action selection and candidate ranking. Failure only sets
`optical_consistency=false`; it does not erase an engineering metric effect.

## Statistics

Each sequence contributes four target-block gains. Use a hierarchical
bootstrap that resamples sequences then target blocks. Pixel-level significance
is forbidden. Report texture and gradient quartiles as diagnostics.

## Engineering Advancement Gate

Advance only if:

1. asymmetric and symmetric synthetic gates pass in both descriptor directions;
2. an identical complete action is selected in at least three of four folds in
   every sequence;
3. cross-descriptor target top-1 improves at least 3 points and pairwise at
   least 2 points in every sequence;
4. selected one-sided action exceeds shared blur by at least 2 top-1 points and
   wrong-side blur by at least 3 points in every sequence;
5. hierarchical 95% lower bounds for selected-versus-none and
   selected-versus-shared top-1 gains are positive.

Noise/aliasing and raw spectral results determine attribution flags, not this
engineering gate. Any engineering-gate failure closes the fixed global
Gaussian screen with no bank, kernel, descriptor, spatial, or loss sweep.
Passing authorizes only a complete frozen-SAV comparison against direct
Bradley-style local equalization; it does not authorize training or a paper
claim.
