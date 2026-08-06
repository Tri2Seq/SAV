# Round 4 Review

## Verdict

**REVISE**, overall score **6.6/10**. Stage-0 descriptor diagnostic: **GO**.

| Dimension | Score |
|---|---:|
| Problem Fidelity | 9/10 |
| Method Specificity | 6/10 |
| Contribution Quality | 5/10 |
| Frontier Leverage | 7/10 |
| Feasibility | 8/10 |
| Validation Focus | 7/10 |
| Venue Readiness | 5/10 |

## New Evidence

The same-time 3x3 coarse-neighborhood oracle improves macro EPE from
`1.507658` to `0.993594`, a 34.1% ceiling, with all-three potential on every
clip. Hard clipping the pretrained 27-way mask to its center nine candidates
instead worsens EPE to `1.519845`.

This establishes candidate availability and a candidate-weighting failure,
but not descriptor identifiability or novelty.

## Required Correction

The method must use the exact validated same-time 3x3 coarse candidates, not
fixed `D_sav +/- 4` candidates. Stage-0 must compare parameter-free quarter,
half, and cross-scale-disagreement selectors on identical candidate support.

The strongest direct conventional baseline freezes SAV and retrains its
existing mask predictor to weight only the current-time nine candidates.
The learned evidence head must not be implemented before the frozen
descriptor diagnostic passes.

