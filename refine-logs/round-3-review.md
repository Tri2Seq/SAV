# Round 3 — Independent Review

## Score and verdict

7/10 — **NOT READY**.

## Strongest contribution

K=16 now passes its candidate gate on d4k3/d5k1: recall@2 is
94.58%/92.80%, and it captures about 89.6%/90.2% of the dense-range oracle EPE
reduction. The normalized continuation/reset/emission recurrence is a valid
conditional filtering computation.

## Fatal weaknesses

1. Low-frequency output residuals do not prove anchor-relative residual
   persistence along tissue tracks.
2. The factors are heuristic and discriminative, so “physically derived
   Bayesian filtering” would overstate the method.
3. Diffuse local matching is not identical to occlusion; reset bounds and rates
   need specification and controls.
4. The collapsed-identity local-cost control is not fully defined.
5. Candidate evidence is still based on only three validation clips and must be
   recomputed with uncertainty and region/horizon breakdowns.

## Required revisions

Measure the transition premise directly; fully specify the strongest propagated
cost control; freeze/reset and fallback protocols; narrow novelty to an
empirically necessary state; add confidence intervals and independent temporal
metrics.

## Decisive requirement

Anchor-relative transitions must beat raw-disparity transitions under identical
candidates. APCT must beat fair per-frame, best-warp, and propagated-cost
controls by at least 3% relative EPE and capture at least 25% of their remaining
oracle gap.

## Revised thesis

Given a frozen SAV depth anchor, APCT uses a normalized local-correspondence
filter to retain and test persistent anchor-relative correction modes, improving
endoscopic stereo only when those paths outperform matched collapsed
temporal-cost controls.
