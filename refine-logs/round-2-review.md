# Round 2 — Independent Review

## 1. Score and verdict

6/10 — **NOT READY**.

## 2. Strongest contribution

The proposal now preserves an immutable frozen-SAV anchor and infers over
counterfactual disparities and local temporal correspondences instead of
smoothing one output. The fixed 3x3 support and single emission scorer are
constrained. The range-oracle versus ranked-candidate gap identifies candidate
ranking/selection as a concrete bottleneck.

## 3. Fatal weaknesses

1. Raw disparity constancy along a 2D track is physically false under endoscope
   motion, depth change, and tissue deformation.
2. The reset/birth competitor and normalization are absent from the displayed
   recurrence, so it is not yet a reproducible posterior.
3. Mutual-softmax local matching is still a fixed correspondence estimator and
   must be described and controlled as such.
4. Outside-support training is incoherent: a wrong anchor cannot be labelled as
   correct merely because no candidate covers ground truth.
5. Mean oracle EPE does not support the proposed 95% recall threshold.

## 4. Novelty collisions

BiDAStereo remains a close aligned cost-propagation collision; anchored top-K is
a discretized multimodal cost volume related to Parameterized Cost Volume; the
recursion is a standard spatially coupled HMM unless its retained identity and
motion marginalization create an effect unavailable to matched propagated-cost
baselines.

## 5. Required revisions

1. Transport a mode-relative quantity or use frozen-feature compatibility
   rather than raw-disparity equality.
2. Give the complete normalized recurrence, reset, visibility, resolution, and
   feasible tensor implementation.
3. Exclude outside-support GT from selection loss, report it, and use anchor
   only as an inference fallback.
4. Replace unsupported recall gates with measured inclusion curves.
5. Include matched fixed-flow, best-warp, local-cost-volume, and
   BiDAStereo-like controls.
6. Test the endoscopic mechanism with controlled radiometric interventions.

## 6. Decisive experiments

Audit candidate inclusion and oracle metrics; measure inference gain beyond
per-frame and one-warp controls as a fraction of residual headroom; then test
whether incremental benefit increases under controlled spatially varying
left/right photometric corruption and transfers to d8--9 and DRENDS.

## 7. Revised thesis

Using frozen SAV candidates with an immutable SAV fallback, APCT marginalizes
bounded local correspondence paths to select disparities only when cross-time
feature evidence resolves radiometrically induced ambiguity, rather than
assuming a single temporal warp or raw disparity constancy.
