# Result-to-Claim Review

## Verdict

- Claim A, cached-history mechanism: `no` (high confidence).
- Claim B, no-history backbone transplant: `partial` (high confidence in
  verdict; low confidence that the effect will replicate).

## What the Results Support

The ordered StreamVGGT branch is sometimes competitive, but it fails the
frozen accuracy and mechanism gates. The separately trained no-history branch
improves step-200 development macro EPE by 9.37%, Bad2 by 11.60%, and depth
MAE by 10.92% relative to VDA. It improves EPE on two of three sequences and
has the same direction at step 150. This supports an exploratory,
configuration-specific transplant hypothesis.

## What the Results Do Not Support

The ordered branch loses to trained no-history by 6.51% EPE. Removing history
from the ordered checkpoint does not degrade EPE, so cached preceding-frame
context is contradicted as the cause of the gain. The raw epipolar probe does
not support intrinsic StreamVGGT feature superiority.

The pilot does not establish seed robustness, full-training persistence,
external validity, superiority to CUT3R or other geometry backbones, or
doctoral-level novelty. The no-history winner was selected after observing a
four-branch development tournament.

## Frozen Claim Revision

Under the tested frozen StreamVGGT-to-SAV integration, ordered incremental K/V
history provides no measurable benefit over position-matched no-history
features and is not responsible for the aggregate improvement.

In a single-seed, post-selection SCARED development pilot, a frozen
position-matched no-history StreamVGGT depth-head feature transplant improves
an adapted SAV model over its VDA counterpart at 200 updates. This is a
confirmation candidate, not evidence of temporal-cache effectiveness,
intrinsic feature superiority, or general endoscopic-stereo improvement.

## Confirmation Authorization

A one-time d6/d7 evaluation is authorized only after freezing a post-selection
addendum. It must evaluate VDA, no-history, ordered, and singleton using their
existing step-200 checkpoints.

The no-history candidate must satisfy all of:

1. At least 5% equal-sequence macro EPE improvement over VDA.
2. EPE improvement on at least 6/10 keyframes.
3. Positive macro EPE direction separately on d6 and d7.
4. Directional macro Bad2 and depth-MAE improvement.
5. Paired two-level bootstrap 95% EPE-gain interval excludes zero.
6. Lower macro EPE than both ordered and singleton.

The interval quantifies evaluation-sampling uncertainty only. The confirmation
set is branch-locked for this pilot but is not globally untouched.
