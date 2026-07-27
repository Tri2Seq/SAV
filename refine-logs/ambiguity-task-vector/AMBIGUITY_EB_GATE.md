# Coordinate-wise ambiguity shrinkage gate

Date: 2026-07-27

## Question

Can seed disagreement identify non-transferable adaptation coordinates without
validation tuning? Five matched 500-step SCARED adaptations were treated as
samples around a shared task vector. Each coordinate used the positive-part
empirical-Bayes estimator

`tau2 = max(mean_delta^2 - variance_delta / S, 0)`

`shrink = tau2 / (tau2 + variance_delta / S)`.

The merged checkpoint is `base + shrink * mean_delta`.

## Result

The estimator has mean shrinkage 0.135786 and sets 82.8644% of floating
coordinates exactly back to the released checkpoint.

| checkpoint | EPE | bad-2px | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|
| ordinary five-seed mean | **3.727620** | **43.5343%** | **2.42612 mm** | **0.043594** | **0.807343 mm** |
| coordinate-wise EB | 3.882206 | 44.4437% | 2.54063 mm | 0.045852 | 0.809184 mm |

Metrics are macro means over held-out d3k3, d4k3, and d5k1.

## Decision

**FAIL.** Coordinate independence is an invalid representation of adaptation
ambiguity for this network. No threshold, layer selection, or shrinkage
strength sweep is authorized. A later ambiguity model must operate in an
identifiable function space rather than assigning scientific meaning to
individual weight coordinates.
