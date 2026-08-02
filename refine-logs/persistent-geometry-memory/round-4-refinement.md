# Round 4 Refinement: Reversible Geometry Commitment

## Evidence-driven pivot

The corrected Gate 0 used the released PPMStereo checkpoint and generated the
baseline and alternatives in the same forward pass. On all d6/d7 development
clips, PPMStereo achieved 1.8544 EPE / 20.9633% Bad2, whereas the raw
correlation-only K=4 oracle achieved 3.5655 / 42.6825%. The pre-decoder sparse
posterior route is closed before training.

The surviving hypothesis is narrower: preserve the completed PPMStereo output
as candidate 0 and generate three GT-free, anchor-separated epipolar
counterfactuals from the same frozen features. On hard development clips this
set has nontrivial oracle headroom. RGC asks whether explicit stereo-temporal
geometry can identify a useful counterfactual without GT.

## Frozen state construction

For each pixel and frame, the K=4 state is

`{released PPMStereo MAP, counterfactual 1, counterfactual 2, counterfactual 3}`.

Candidate generation, current-pair energy, and left/right temporal descriptor
matching are frozen. A candidate disparity transports through time by tracking
both its left coordinate and its candidate-implied right coordinate; their
next-frame horizontal separation defines the transported disparity. The cache
contains only explicit scalar observables and candidate maps, never decoder
tokens or trainable dense features.

## Restricted inference pilot

The unary may use only candidate validity, current-pair energy, anchor
indicator, energy margin, and distance from the anchor. The transition may use
only transported-disparity residual, left/right match scores, and validity.
All weights are globally shared scalars. Exact log-space sum-product operates
on the K=4 temporal chain, and the output is a discrete candidate argmax. No
blend, residual head, GRU, Transformer, generic PostNet, or backbone unfreezing
is allowed in the first pilot.

Training labels retain the anchor unless a valid counterfactual improves GT
absolute error by at least 1 px. Otherwise the best valid counterfactual is the
label. Seed 0 is used first. The EndoDAV SCARED video manifest supplies 24
d1--d7 training clips and three d1--d7 validation clips. Datasets8--9 remain
unread until the method and checkpoint rule are frozen.

## Promotion certificate

RGC is promoted only if it beats the frozen anchor, node-only selection,
shuffled temporal transitions, and a parameter-matched generic selector on
both EPE and Bad2 without worsening temporal consistency. For claimed repaired
commitments, the evidence must show: anchor error above 2 px; a GT-free
counterfactual within 2 px; a positive node-only anchor margin; a real-message
margin reversal selecting that counterfactual; loss of the switch when the
message is removed or shuffled; and a material error reduction after the
switch.
