# Round 1 Hostile Review

## Verdict

- Overall: 5.7/10
- Decision: REFINE

| Criterion | Score |
|---|---:|
| Problem fidelity | 9.0 |
| Method specificity | 5.5 |
| Contribution quality | 4.0 |
| Frontier leverage | 6.0 |
| Feasibility | 6.5 |
| Validation focus | 4.5 |
| Venue readiness | 4.0 |

## Fatal Issues

Fixing the horizontal coordinate with ground-truth disparity does not isolate a
physical rectification residual. Horizontal subpixel error, ground-truth
projection error, interpolation phase, and oblique texture can all project a
two-dimensional correlation ridge into an apparently stable vertical shift.
The probe must measure a two-dimensional score surface and profile or
marginalize the horizontal nuisance coordinate.

Even/odd frames are near-duplicate observations rather than independent
temporal validation. The same fused SAV descriptor cannot both fit and confirm
the field. Cross-sequence and sign-flipped controls do not exclude a fixed
descriptor bias. Required controls include separated temporal blocks, an
independent descriptor, zero/injected-warp recovery, left/right swap
equivariance, visibility/boundary masking, and ground-truth-age stratification.

Pixels are not independent samples. Inference must operate on
sequence-by-nonoverlapping-block units with clustered uncertainty. Candidate
ranking alone is insufficient; an oracle field must improve full frozen SAV
EPE/Bad2 before a trainable pilot.

The six-parameter empirical vertical field is not necessarily a legal stereo
geometry. If retained, it cannot be called self-calibration. A physical claim
requires a constrained rectification transform and fully frozen coordinate
conventions.

The deployment path is missing. A minimum admissible estimator uses a causal
prefix, high-confidence bidirectionally consistent two-dimensional matches, a
robust low-dimensional physical transform, convergence checks, and a zero-field
fallback. A no-GT estimator must retain most oracle downstream gain.

Finally, low-order residual rectification and temporal consensus are classical.
A doctoral contribution would require a newly measured endoscopic failure and
an uncertainty-driven mechanism not reducible to F/H-RANSAC or existing online
rectification.

## Mandatory Revisions

1. Replace the one-dimensional probe with a two-dimensional score surface and
   explicit horizontal nuisance handling.
2. Add an independent descriptor and synthetic-warp recovery.
3. Replace even/odd splits with separated temporal blocks and add visibility,
   boundary, and ground-truth-age controls.
4. Freeze all pixel-center, resize, sampler, temperature, and candidate
   conventions.
5. Add full frozen-SAV EPE/Bad2 oracle gates.
6. Specify a causal no-GT prefix estimator and zero fallback.
7. Use a legal geometry or remove the self-calibration claim.
8. Compare against the nearest online rectification and surgical calibration
   literature.
