# Research Proposal: Binocular Frequency Equalization Gate

## Problem Anchor

- Bottom-line problem: obtain a large, defensible accuracy improvement for
  endoscopic stereo video, sufficient for a doctoral thesis under hostile
  review.
- Must-solve bottleneck: change correspondence evidence in a way tied to
  measurable endoscope hardware, with metrics taking priority over theoretical
  packaging.
- Non-goals: a generic deblurring network, output smoothing, post-failure
  parameter search, or claiming novelty for known sharpness equalization.
- Constraints: seed-0 pilot first; four GPUs available; d8/d9 untouched;
  directly reuse mature signal-equalization modules if the gate passes.
- Success condition: a camera-specific frequency correction selected on source
  temporal blocks must improve target-block stereo candidate ranking and beat
  compute/capacity-matched shared blur.

## Grounding and Novelty Limit

- Bradley and Beeler, *Local Signal Equalization for Correspondence Matching*,
  ICCV 2013, already equalizes local frequency content through scale space for
  stereo correspondence.
  https://openaccess.thecvf.com/content_iccv_2013/html/Bradley_Local_Signal_Equalization_2013_ICCV_paper.html
- Chen et al., *Degradation-Agnostic Correspondence From
  Resolution-Asymmetric Stereo*, CVPR 2022, already treats view-dependent
  resolution degradation with feature-metric consistency.
  https://openaccess.thecvf.com/content/CVPR2022/html/Chen_Degradation-Agnostic_Correspondence_From_Resolution-Asymmetric_Stereo_CVPR_2022_paper
- Endoscope MTF is an established hardware quality quantity; stereo-endoscope
  calibration work does not by itself make frequency equalization novel.

Therefore this gate is an engineering/mechanism screen, not a paper claim. A
future doctoral contribution would require a new interaction between
depth-varying endoscopic optics and stereo evidence beyond existing local
equalization, plus decisive full-model gains.

## Falsifiable Hypothesis

One camera in the binocular endoscope has a stable excess high-frequency
response relative to the other. Matching improves when only the sharper view is
low-pass filtered to the other view's effective bandwidth. If improvement comes
from generic denoising or regularization, a shared blur applied to both views
should match it.

## Frozen Scale-Space Screen

Use the exact released SAV fused quarter-resolution correspondence features and
an independent raw gradient-ZNCC descriptor. Define a fixed Gaussian bank at
the 256x320 input canvas:

`sigma in {0.5, 1.0, 1.5, 2.0}` pixels.

The admissible actions are:

- `none`;
- blur left only by `sigma`;
- blur right only by `sigma`.

For every source block, select the action maximizing correct-vs-horizontal-hard
negative pairwise accuracy at GT disparity. Re-extract SAV features after
image-domain blur. For a target block, aggregate the other three source-block
actions by majority camera side and median sigma, then evaluate once.

Use the same training sequences and separated blocks as the epipolar protocol:
`d1_k1`, `d2_k1`, `d5_k2`; blocks `[0,10)`, `[20,30)`, `[40,50)`, `[60,70)`.
Each sequence contributes four target-block clusters.

## Controls

- `none`: original images.
- `shared blur`: apply the selected sigma to both views.
- `wrong side`: apply the same sigma to the opposite camera.
- `action association shuffle`: transfer source-block actions to target blocks
  after deterministic reassignment.
- independent descriptor crossing: SAV selects and ZNCC scores, then ZNCC
  selects and SAV scores.
- synthetic asymmetric blur: known left/right Gaussian degradations must select
  the correct sharper camera and recover candidate ranking; symmetric blur must
  not produce a camera-specific preference.

Cross-sequence transfer is diagnostic, not a required failure, because the
same physical rig may be shared.

## Masks and Statistics

Use valid GT disparity, a fixed four-feature-pixel boundary, exclude the top
10% disparity-gradient band, and report texture/gradient quartiles. Metrics are
top-1 and pairwise accuracy over fixed horizontal offsets
`{-4,-2,-1,0,1,2,4}`. Inference uses sequence-to-target-block hierarchical
bootstrap; pixel-level significance is forbidden.

## Preregistered Gate

Advance to complete frozen-SAV inference only if:

1. synthetic asymmetric and symmetric controls pass for both descriptor
   directions;
2. the selected camera side agrees across at least three of four source blocks
   in every sequence;
3. cross-descriptor target-block top-1 improves by at least 3 points and
   pairwise accuracy by at least 2 points in every sequence;
4. selected one-sided blur exceeds shared blur by at least 2 top-1 points and
   wrong-side blur by at least 3 points in every sequence;
5. the hierarchical 95% lower bound for one-sided versus none and one-sided
   versus shared is positive.

Failure closes global PSF asymmetry without sigma, kernel, descriptor, spatial
field, or loss sweeps. Passing authorizes a separate proposal comparing direct
reuse of local signal equalization with the minimal camera-specific action
inside complete frozen SAV.
