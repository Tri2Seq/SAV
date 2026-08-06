# Round 3 Results: Normalized AAPC Rejected

The frozen candidate-ranking probe favored strict warp-after normalized
correlation on all eight d6/d7 clips, but the trained model did not.

With identical 50-step, seed-0, d1--d5 training at core LR `1e-5`:

| variant | d6/d7 EPE | Bad2 |
|---|---:|---:|
| ordinary continuation | 1.95189 | 18.1038 |
| normalized, evidence LR 3e-4 | 1.95657 | 18.1045 |
| normalized, evidence LR 1e-3 | 1.96068 | 18.1063 |
| raw-gain control, evidence LR 1e-3 | 1.95909 | 18.1129 |

The earlier apparent `1.84%` gain came from changing the core learning rate,
not normalized evidence. This route is closed.

Datasets 8 and 9 were not accessed.
