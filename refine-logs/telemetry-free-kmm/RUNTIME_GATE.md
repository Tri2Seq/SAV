# Online Runtime Gate

## Measurement Boundary

The file-based evaluation CLI includes image reads, `.npy` reads/writes,
printing, and one-time library initialization. Those costs are not part of an
online stream in which the current images and stereo predictions already reside
in memory. Component timings are therefore recorded inside the estimator.

On d6k1, after the first PnP warm-up call, frames2--19 have:

| Component group | Mean | Median | p95 |
|---|---:|---:|---:|
| SIFT detection + matching + PnP | 40.20 ms | 39.56 ms | 44.36 ms |

This is 24.88 FPS for automatic direct motion. Anchor detection is a one-time
60.9 ms operation. Steady PnP itself is approximately 2.4 ms; the first call
has a one-time 318 ms initialization cost.

The existing in-memory CUDA KMM render benchmark is 0.639 ms mean (0.312 ms
median, 0.344 ms p95). Sequential motion plus rendering is therefore about
40.84 ms, or 24.5 FPS, excluding the already-required stereo forward pass.
CPU motion estimation can overlap the GPU stereo branch in a streaming system.

## Decision

The predeclared 15-FPS incremental-motion budget passes. A learned PoseNet is
not justified by the current evidence and is removed from the primary method.
Reused LAS2 feature matching remains a possible engineering optimization, not
a required research component.
