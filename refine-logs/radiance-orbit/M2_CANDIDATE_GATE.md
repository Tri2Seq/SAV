# M2 Candidate-Order Gate

Date: 2026-07-27

## Outcome

**FAIL. Candidate-order SCR-DRO is rejected.**

The augmentation-only and SCR-DRO pilots used the same released checkpoint,
one SceneFlow clip, rank-8 matching adapter, seed, 100-step schedule, three
surface environments, worst-environment selection, and clean/worst recurrent
losses. The only difference was
\(\lambda_{\rm SCR}=0\) versus \(0.02\). The nonzero weight was frozen from the
initial loss scale before either run completed.

| held nuisance metric | augmentation only | SCR-DRO | relative gain |
|---|---:|---:|---:|
| worst candidate loss | 2.39576 | 2.39022 | 0.23% |
| worst candidate misorder | 0.16110 | 0.16068 | 0.26% |
| worst recurrent EPE | 0.191581 | 0.191564 | 0.009% |
| clean EPE | **0.155113** | 0.155153 | -0.025% |

Common support was 74.7% of clean geometric support. The implementation passed
the identity, sign, gradient-order, and end-to-end smoke checks.

The effect is far below the predeclared 3% mechanism threshold. Learning-rate,
rank, and loss-weight sweeps are prohibited as rescue attempts. The exact
candidate-order objective and shared linear matching adapter are closed.

## What Survives

M1 remains positive and logically independent: correct surface transport
matched held d6--7 radiance statistics substantially better than shuffled,
shared-view, image-plane, and global controls. The next experiment tests that
validated environment model as a direct, fully supervised intervention with
matched transport ablations. It makes no candidate-order or DRO claim.
