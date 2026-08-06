# Round 0 Hostile Review

## Verdict

Do not implement the proposed global top-K coarse search.

Scores: problem fidelity 8.5/10, correctness 4.5/10, novelty honesty 9/10,
feasibility 6/10, likelihood of a large gain 3/10.

## Decisive Objections

1. SAV's coarse AAPC is not a conventional narrow local correlation. Its
   1x9-by-1x9 all-pair patches cover relative offsets approximately
   `[-8, 8]` at 1/16 scale, or about +/-128 input pixels. On sampled d1--d4
   clips, coarse GT p99 is 3.5--5.0 and at most 0.17% exceeds 8. A missing
   search range is therefore not established as the primary failure.
2. A final 3x3 disparity oracle does not show that a missing global coarse mode
   caused the error. It can also reflect local updater and selection errors.
3. Per-pixel top-K branches ranked by score have no stable branch identity
   across space or time, which conflicts with SAV's 3D recurrent updater.
4. The same VDA feature would both generate and select modes, so failures from
   specularity or exposure mismatch can survive the proposed search unchanged.
5. MC-Stereo already establishes multi-peak cascade search. A direct transplant
   can be an engineering baseline, not the doctoral contribution.

## Required Evidence

Before revisiting multi-hypothesis search, measure candidate recall, refined
branch oracle error, and selector agreement on datasets 1--7. Branches must be
ordered geometrically rather than by framewise score.

## Resulting Pivot

The strict final checkpoint gives 1.96413 macro EPE on d6/d7. A same-time 3x3
convex oracle reduces it to 1.24221, but GT lies inside the local convex hull
for only 28.25% of pixels and d7k3 remains at 5.00499. This rejects an
output-selector-only route and supports an upstream wrong-basin/evidence
problem. The next gate must test mature stereo evidence directly.
