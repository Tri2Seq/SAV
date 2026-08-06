# Round 2: Empirical Decision

## Decision

The PPSNet-based Near-Field Epipolar Evidence route is rejected at Gate 0. It
is not promoted to recurrent training or datasets8--9 evaluation.

## Output complementarity diagnostic

The bounded PPSNet teacher proposal has substantial but unavailable oracle
headroom on all eight datasets6--7 clips. Against the Robust-BiDA anchor, a
per-pixel oracle reduces EPE from 1.43641 to 1.13261 (21.15%) and Bad2 from
15.8017% to 9.0973% (42.43%). The proposal wins on 28.10% of valid pixels.
Oracle gains are 28.72% EPE in saturated pixels and 16.96% in the large-
disparity quartile. Fixed fusion improves only 0.93% EPE and 1.89% Bad2.

This establishes complementarity, not a selectable method.

## Candidate-level falsification

At identical GT-centered epipolar candidates, all four frozen PPS near-field
feature layers are weaker than their dimension-matched RGB-DINO layers on both
datasets6 and 7. A scale-invariant PPS surface-gradient descriptor is mixed:
it improves margin on one d6 pair but lowers top-1, and loses on the other d6
pair and both d7 pairs.

A matched 24,576-parameter 384-to-64 epipolar projection was then trained for
2,000 seed-0 steps. With datasets1--5 training, validation candidate top-1 is:

- RGB-DINO: 38.75% on d6 and 43.74% on d7;
- PPS near-field: 33.10% on d6 and 30.34% on d7.

Training only on calibration-reliable datasets1--3 produces the same ordering.
The near-field representation therefore lacks the transferable candidate
ordering required by NFEE; more recurrent training would not isolate the
claimed mechanism.

## Correlation-level controls

Parameter-free cosine, high-pass, gradient, and composite illumination-
invariant residual correlations were injected directly into released
PPMStereo. On the matched five-frame datasets6--7 pilot, the unchanged model is
1.31700 EPE / 12.84270% Bad2. The best invariant variant is worse at
1.33874 / 13.44323%.

The learned RGB-DINO projection was also injected as a variance-matched
all-pairs correlation residual. The best fixed coefficient, beta=0.2, reaches
1.31250 EPE / 12.77674% Bad2: only 0.34% and 0.51% relative improvements.
Larger coefficients regress. This is useful evidence for a future RGB-DINO
candidate branch, but it does not meet the 5% promotion gate and is not a
near-field contribution.

## Claim consequence

The title **Leveraging Near-Field Lighting for Binocular Depth Estimation from
Endoscopy Videos** is not yet empirically supported. The current PPS graft,
analytic brightness cue, output fusion, invariant correlation, and surface
feature likelihood all fail the required transfer test. They must not be
packaged as a successful mechanism.

The surviving performance direction is explicit large-disparity re-decision
using calibrated RGB foundation features inside PPMStereo, together with the
existing SAV temporal state. Near-field lighting may return only if a future
component beats an RGB-matched and attenuation-ablated control on datasets6
and 7 separately.
