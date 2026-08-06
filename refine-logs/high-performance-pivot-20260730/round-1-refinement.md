# Refined Proposal: Epipolar Evidence Residual Reconstruction

## Anchor Check

- The target remains a fixed model with at least 10% macro EPE reduction
  over promoted SAV (target EPE at most 1.356892), simultaneous Bad1/Bad2
  improvement, and all-three wins on at least 6/8 SCARED d8/d9 clips.
- Same-data d8/d9 training is development evidence only. A PhD-level claim
  additionally requires clip- or device-held-out confirmation.
- No selector, output ensemble, raw cross-time disparity averaging, or
  ornamental theoretical module is introduced.

## Falsifiable Bottleneck Test

Let `d_t` be SAV's final quarter-resolution disparity and `D*` the
full-resolution ground truth.

1. **Same-time convex oracle:** for each valid full-resolution pixel, choose
   the convex combination of the current-time 3x3 coarse neighborhood that
   minimizes absolute error. For scalar disparity this is the projection of
   `D*` onto the interval spanned by those nine values.
2. **Bounded residual oracle:** project `D*` onto
   `[U(d_t)-r, U(d_t)+r]` for predeclared radii. This measures how much error
   a local epipolar residual head could remove without changing the matcher.

Proceed only if a realistic bounded oracle provides at least 12-15% macro
EPE headroom and improves Bad1/Bad2 on at least 6/8 clips. Otherwise abandon
the reconstruction route.

## Method Thesis

Correct SAV's coarse video disparity with current-frame high-resolution
stereo evidence, while retaining temporal information only through SAV's
motion-aware hidden state.

## Core Mechanism

For a full-resolution query pixel `q`, bilinearly upsample the current
quarter-resolution estimate:

`d0(q) = U(d_t)(q)`.

Sample high-resolution left and right descriptors along the rectified
epipolar line at candidate disparities

`C(q) = {d0(q) + k*Delta | k=-K,...,K}`.

Form candidate evidence

`e_k(q) = <f_L(q), f_R(x-d0(q)-k*Delta,y)>`

and predict a normalized local posterior using the candidate evidence,
SAV's temporally informed hidden state `h_t`, and a high-resolution context
feature:

`p_k(q) = softmax_k g(e_k(q), h_t(q), c_L(q))`.

The corrected disparity is

`D(q) = d0(q) + sum_k p_k(q) k*Delta`.

The residual path is zero-initialized, so the new model initially reproduces
the pretrained SAV output. It uses no neighboring-frame disparity values;
occlusion and endoscope motion therefore cannot invalidate its geometry.

## Minimal Implementation

- Reuse SAV's matcher, VDA prior, recurrent update state, and existing image
  encoder features.
- Add one vectorized epipolar candidate sampler and one shallow posterior
  head at the final quarter-to-full-resolution stage.
- Train the head first with the SAV core frozen. Jointly fine-tune only if
  the frozen-core head passes its kill-shot comparison.
- Optionally distill LAS2-H's local candidate posterior during training only
  if a posterior diagnostic shows complementary rank information. The
  deployed model remains single-branch SAV plus the residual head.

## Physical Interpretation

For calibrated rectified stereo, `Z=fB/d` and
`delta Z ~= -(fB/d^2) delta d`. Near-field endoscopy produces large
disparities and sharp occlusion boundaries. A local epipolar posterior uses
the actual right-image evidence needed to correct coarse disparity bias,
instead of treating spatial smoothness or adjacent-frame coordinates as
geometry.

## Validation

1. **Headroom:** native SAV, same-time convex oracle, and bounded residual
   oracle on all eight d8/d9 clips.
2. **Mechanism:** matched continued-training SAV, parameter-matched
   convolutional residual head, and epipolar-evidence residual head.
3. **Generalization:** seed-0 d8/d9 clip-LOCO, followed by one locked
   device-held-out evaluation using SCARED d1-7/Flex for training and
   SERV-CT or an untouched device for testing.

The method advances only at at most 1.356892 EPE, simultaneous macro Bad1
and Bad2 gains, and at least 6/8 all-three clip wins.

## Simplicity Check

The proposal contains one new deployed component: a local epipolar residual
decoder. Removing it returns the exact pretrained SAV model. The discarded
continuous-time query, temporal mixing, consistency loss, selectors, and
ensembles are not part of the method.

