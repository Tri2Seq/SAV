# Four-Mechanism Gate — Round 1

All candidates use released SAV, seed 0, the same official datasets 1--7
training split and data order, 500 updates, and identical optimization. Only
the auxiliary mechanism differs. Selection uses held d3k3/d4k3/d5k1; sealed
d8k4/d9k4 were not read.

## Aggregate result

| mechanism at step 500 | EPE | bad-2 | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|
| direct | 4.1843 | 47.9989 | 2.6983 | 0.04889 | 0.81508 |
| temporal increment | 4.2104 | 47.8765 | 2.7269 | 0.04946 | 0.81627 |
| disparity-range risk | **4.1722** | **47.5530** | **2.6807** | **0.04862** | 0.81508 |
| photometric-hard risk | 4.1792 | 47.9396 | 2.6852 | 0.04863 | 0.81651 |
| surface-gradient risk | 4.1934 | 47.7596 | 2.6898 | 0.04883 | 0.81600 |

Disparity-range weighting is the only candidate with a persistent step-500
gain across all four spatial metrics and no material DTCE change. Its EPE gain
is only 0.29%, so it passes direction selection but not an algorithmic claim.

## Clip localization

| model | d3k3 EPE | d4k3 EPE | d5k1 EPE |
|---|---:|---:|---:|
| direct | 0.9308 | 5.5534 | 6.0686 |
| disparity-range risk | 0.9344 | 5.6293 | **5.9528** |
| temporal increment | **0.9270** | **5.5022** | 6.2021 |

Range weighting and temporal increments have complementary failure patterns.
Range weighting improves all four GT-disparity quartiles on d5k1, rather than
only the largest-disparity bin. The next gate therefore tests coupled
range-motion risk, not a larger scalar weight sweep.
