# Round 4 — Independent Review

## Score and verdict

6/10 — **NOT READY**.

## Strongest contribution

The quadrilateral transition is geometrically more coherent than disparity or
residual constancy. A correct adjacent-time stereo candidate pair induces a
right-camera temporal edge, so two-view temporal evidence can reject a bad
per-frame stereo alternative.

## Fatal weaknesses

1. The transition evidence uses an oracle previous right path; the actual
   posterior may never retain it.
2. Visibility, all-invalid candidates, tool occlusion, and uniformly bad right
   matches are not handled.
3. The easy-clip oracle loop is much worse than SAV, and posterior-margin safety
   is unproven.
4. Index-aligned and single-MAP controls are knowingly weak.
5. Right descriptor dot products make the true cost proportional to descriptor
   dimension; the initial compute statement was incomplete.

## Novelty collisions

BiDAStereo, generic cycle consistency/tracking, Lai et al. CVPR 2019
spatiotemporal two-warp consistency, and sparse HMM/cost-volume filtering are
all direct neighboring ideas. Novelty can only be the inference-time bounded
posterior over multiple anchored candidates and uncertain paths on frozen SAV.

## Required revisions

Replace oracle evidence with non-oracle filtering; add an uninformative/null
transition and rigorous validity; show a globally frozen risk--coverage rule;
use strong one-step mixture and continuous re-associated cost controls; narrow
the novelty claim and report real compute.
