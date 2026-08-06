# Round 2 Hostile Review

## Verdict

- Overall: 7.2/10
- Decision: REFINE
- Implementation authorization: PROHIBITED pending six protocol corrections

| Criterion | Score |
|---|---:|
| Problem fidelity | 9.5 |
| Method specificity | 7.0 |
| Contribution quality | 6.5 |
| Frontier leverage | 7.0 |
| Feasibility | 7.5 |
| Validation focus | 6.0 |
| Venue readiness | 6.0 |

## Required Corrections

1. Define synthetic identity on a known-zero synthetic pair, inject in the image
   domain, re-extract both descriptors, and add horizontal-anchor jitter.
2. Specify pixel-center-aware `K_canvas`, homography direction, pullback, and
   feature-scale conjugation.
3. Fit only rectified vertical error; use profiled horizontal offset only to
   locate the observed right coordinate.
4. Remove within-sequence rotation shuffle and cross-sequence failure as hard
   gates. A real sequence-shared or rig-shared rotation may transfer.
5. Aggregate all source blocks for each target block, then perform hierarchical
   sequence-to-target-block bootstrap.
6. Remove the duplicate Phase-B point baseline and make Phase-C/Phase-D gain
   gates logically compatible.

## Novelty Assessment

Calibration-posterior covariance marginalized inside stereo correlation is a
real but conditional delta over the cited CVPR 2024/2025 point-estimate
rectification methods. The contribution is not covariance estimation alone;
it requires calibrated uncertainty, efficient AAPC marginalization, and causal
evidence that posterior-shaped support beats a point estimate specifically in
high-uncertainty endoscopic evidence.
