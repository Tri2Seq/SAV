# Round 1: Near-Field Epipolar Evidence

## Anchor check

The immutable target remains metric, temporally stable depth from rectified
stereo endoscopic RGB video. Training uses datasets1--5, selection uses
datasets6--7, and datasets8--9 remain sealed. Recorded pose, robot state,
external depth, and test-time calibration files are excluded. PPMStereo/SAV is
the metric and temporal backbone.

The Round 0 output mixture is removed. It was useful only as a complementarity
diagnostic and cannot support the scientific claim.

## Dominant hypothesis

PPS near-field pretraining produces a surface representation whose left-right
agreement increases the correct-disparity margin in endoscopic regions where
natural-image stereo correlation is ambiguous. The representation is useful
only as candidate-wise epipolar evidence; it never supplies metric scale or a
finished depth alternative.

## Near-Field Epipolar Evidence (NFEE)

Run the same frozen PPSNet backbone independently on left and right RGB images.
For each view it exposes two dimension-matched DINO feature families:

- `h_rgb`: DINO features of the original RGB image;
- `h_nf`: DINO features of PPSNet's physically constructed colored
  normal-light-attenuation field.

The second input is constructed by PPSNet from monocular surface normals,
co-located light direction, inverse-square attenuation, chromaticity, and a
specularity mask. NFEE does not use PPSNet's final disparity or refiner.

For every disparity hypothesis `delta` already queried by AAPC, bilinearly
sample the right feature at the rectified epipolar coordinate and compute

`C_nf(x, delta) = mean_g cosine(N_g(h_nf^L(x)), N_g(h_nf^R(x-delta)))`,

where `N_g` is fixed channel-group normalization. Define `C_rgb` identically
from `h_rgb`; it is the matched generic-DINO control. A robust per-frame
median/MAD standardization makes these scores commensurate with native AAPC
evidence without fitting any depth scale.

At each PPMStereo scale, inject

`C'(x,delta) = C_sav(x,delta) + beta_s * a(x) * C_nf(x,delta)`.

`beta_s` is one zero-initialized scalar per scale. In the first pilot,
`a(x)` is a fixed observable reliability term: native SAV ambiguity multiplied
by a non-saturation mask. If a learned calibration is required after the
scalar pilot, it is a shared two-layer 1x1 head using only native correlation
margin, local texture, and saturation. No residual decoder or second temporal
state is introduced. The original recurrent update produces metric disparity
and retains SAV's video memory.

## Large-disparity re-decision

NFEE does not clip output corrections. In ambiguous pixels, AAPC evaluates its
native local hypotheses plus a sparse wider set of epipolar offsets. Every wide
hypothesis is scored by both SAV and NFEE and is accepted only through the
original recurrent posterior. The candidate radius is tied to observable SAV
correlation ambiguity, not ground truth or PPS depth output. A fixed native
window is the first control; adaptive widening is attempted only after the
candidate-margin probe passes.

## Gate 0: no-training representation test

At PPS token resolution, ground truth is used only for offline diagnosis. For
each valid left token, bilinearly query the correct right coordinate and a fixed
set of wrong epipolar candidates at full-resolution offsets
`{-32,-16,-8,-4,4,8,16,32}`. For representation `r`, measure

`M_r = C_r(x,d_gt) - max_{|epsilon|>=4} C_r(x,d_gt+epsilon)`.

Report top-1 candidate accuracy and margin for:

1. native SAV matching features;
2. PPSNet `h_rgb` generic DINO features;
3. PPSNet `h_nf` near-field surface features;
4. `h_nf` with right views shuffled across frames;
5. `h_nf` under monotone tone perturbation and localized saturation.

Use identical candidates and valid masks. Stratify by low texture, saturation,
high left-right residual, large ground-truth disparity, and native SAV
ambiguity. Gate 0 passes only if `h_nf` beats `h_rgb` and shuffled controls,
improves the margin or top-1 direction on datasets6 and 7 separately, and has
its largest advantage in at least two predeclared hard strata.

The prior output-space oracle remains engineering headroom only. It is not
evidence for NFEE.

## Gate 1: recurrent integration

Freeze PPSNet. Train the three `beta_s` scalars first on datasets1--5. Only if
needed, promote to the tiny shared calibrator. Matched runs are:

- unchanged PPMStereo continuation;
- PPMStereo plus `C_rgb`;
- PPMStereo plus `C_nf`;
- NFEE with shuffled right features;
- NFEE with shuffled candidate channels.

Promotion requires at least 5% aggregate EPE improvement over the strongest
pure-RGB anchor, Bad2 improvement on datasets6 and 7 separately, DTCE
non-inferiority within 0.5%, and at least half of the measurable candidate-level
oracle gain. Both shuffles must remove most of the incremental gain.

## Novelty boundary

PPSNet contributes the pretrained near-field surface construction and remains
prior art. SAV contributes natural-video metric stereo and recurrent temporal
reasoning and remains prior art. Unlike output fusion or generic mono-stereo
latent alignment, NFEE defines one explicit epipolar likelihood for every
metric disparity hypothesis and tests whether near-field pretraining changes
the correct-versus-wrong ordering before recurrent commitment.

The claimed contribution is therefore:

> Near-Field Epipolar Evidence converts a monocular near-field surface prior
> into candidate-wise binocular likelihood, enabling SAV to re-decide
> radiometrically ambiguous endoscopic correspondences while retaining metric
> scale and native video inference.

## Stop rule

If the frozen `h_nf` representation does not beat the matched `h_rgb` and
shuffled controls at Gate 0, reject this title and mechanism. Do not rescue it
with a larger network, late fusion, an external pose branch, or broad tuning.
