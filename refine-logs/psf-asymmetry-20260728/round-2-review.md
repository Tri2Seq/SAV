# Round 2 Hostile Review

## Verdict

- Overall: 7.3/10
- Decision: REFINE for any paper claim
- Synthetic-control implementation: AUTHORIZED
- Real screen: conditionally authorized only after all hard synthetic gates pass

| Criterion | Score |
|---|---:|
| Problem fidelity | 9.0 |
| Method specificity | 8.0 |
| Contribution quality | 5.0 |
| Frontier leverage | 6.5 |
| Feasibility | 9.0 |
| Validation focus | 8.0 |
| Venue readiness | 5.0 |

The complete-action source-macro selection, exact Gaussian operator,
shared/wrong controls, and engineering/attribution split are approved. The
epsilon tie set is defined as `score >= best - 0.0005` in accuracy units, then
resolved by `none`, smaller sigma, and left before right.

For a real stable-action gate, each selector must choose one identical complete
action in at least three of four folds, and the SAV and ZNCC modal complete
actions must be identical.

Synthetic hard cases must use the same four-fold source-selection/target-score
protocol. Failure cannot be rescued with new images, stronger blur, texture
selection, bank changes, or feature-domain filtering.
