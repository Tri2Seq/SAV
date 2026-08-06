# Round 3 Hostile Review

## Verdict

- Overall: 8.2/10
- Decision: REFINE for the full method
- Phase-A implementation: AUTHORIZED
- Phase-B/C/D implementation: PROHIBITED

| Criterion | Score |
|---|---:|
| Problem fidelity | 9.5 |
| Method specificity | 8.5 |
| Contribution quality | 7.5 |
| Frontier leverage | 7.5 |
| Feasibility | 8.5 |
| Validation focus | 8.5 |
| Venue readiness | 7.5 |

The pixel-center intrinsic scaling, forward homography, inverse sampler
pullback, vertical-only residual, image-domain synthetic recovery, horizontal
anchor jitter, target-block clustering, and hard controls are approved.

The Phase-A run manifest must either remove the redundant phrase "compatible
rotation parameters" or bind it to a fixed threshold before reading results.
This implementation uses a covariance-normalized chi-square threshold of
11.345 (three degrees of freedom, 99% quantile).

Phase C must later avoid double-counting prefix evidence, and Phase D must use
the inverse homography pullback with nonnegative sigma-point weights. These are
documented future corrections and do not authorize their implementation now.
