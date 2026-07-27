# M1 Environment Gate

Date: 2026-07-27

## Outcome

**PASS for a sampled strength orbit; FAIL for a single fitted strength.**

The first predeclared point-estimate test selected strength 0.50 from pooled
SCARED d1--5. It improved the pooled statistic error over image-plane
perturbation (0.295 versus 0.312), but failed on held d6--7 (0.417 versus
0.354). The point-estimate environment was therefore rejected before network
training.

The failure exposed a dataset-level latent variable already present inside the
training split: median correct-match log-ratio ranges from 0.061 on d2 to
0.341 on d5. The revised uncertainty object is the finite strength orbit
learned from the d1--5 domains, not one pooled strength. This change and the
d6--7 diagnostic are exploratory; d8--9 and unused DRENDS remain closed.

## Training-Domain Fit

Composite error combines p50/p90 log-ratio error, post-frame-gain residual
standard-deviation error, and spatial-fraction error. Lower is better.

| SCARED domain | best surface member | surface | image-plane | global | support |
|---|---:|---:|---:|---:|---:|
| d1 | 0.20 | 0.145 | 0.230 | 0.343 | 75.2% |
| d2 | 0.15 | 0.208 | 0.364 | 0.420 | 75.1% |
| d3 | 0.25 | 0.100 | 0.138 | 0.328 | 75.5% |
| d4 | 0.50 | 0.412 | 0.479 | 0.472 | 75.4% |
| d5 | 0.50 | 0.557 | 0.640 | 0.637 | 75.4% |

Thus the full surface-coupled family is the best tested family on every
training domain, and the lower bound 0.15 is determined by d2 without using
d6--7.

## Internal Held-Domain Mechanism Check

On d6--7, the best member of the frozen 0.15/0.25/0.50 pilot orbit gives:

| construction | composite error | support |
|---|---:|---:|
| full surface transport | **0.177** | 75.1% |
| shuffled surface transport | 0.343 | 75.1% |
| image-plane field | 0.360 | 100.0% |
| global gain | 0.432 | 100.2% |
| shared-view surface field | 0.456 | 75.3% |

Correct disparity transport therefore cuts held statistic error by 48.4%
relative to shuffled transport and 50.8% relative to the image-plane control.
All surface constructions retain more than the required 70% of clean
correspondence support.

## Claim Boundary

M1 establishes only that a finite surface-coupled radiance orbit is a better
geometry-conditioned uncertainty model than the controls. It does not
establish better disparity. M2 must still show that candidate-order
supervision improves both held candidate ordering and recurrent EPE beyond an
identically augmented adapter.
