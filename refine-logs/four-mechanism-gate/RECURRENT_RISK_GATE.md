# Recurrent Risk Placement Gate

## Held development

The selected final-output objective contains three risks: disparity range,
temporal increments, and surface slope. This gate moves each risk from the
final prediction to all six recurrent refinement predictions.

| recurrent placement | EPE | bad-2 | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|
| direct | 4.1843 | 47.9989 | 2.6983 | 0.04889 | 0.81508 |
| all risks final | 4.1332 | 47.1629 | 2.6428 | 0.04793 | 0.81441 |
| temporal at all iterations | 4.2108 | 48.0423 | 2.7297 | 0.04946 | 0.81479 |
| surface at all iterations | 4.1676 | 47.3160 | 2.6568 | 0.04821 | 0.81500 |
| all risks at all iterations | 4.0615 | **46.9515** | 2.6324 | 0.04765 | 0.81402 |
| **range at all iterations** | **4.0493** | 46.9955 | **2.6321** | **0.04761** | **0.81381** |

Range-at-all improves EPE by 3.23% over matched direct adaptation and improves
all five metrics and all three held clips. The negative temporal-all and
surface-all controls show that the effect is not generic deep supervision.

## Dataset 8/9 video test

The frozen range-at-all candidate does not improve aggregate test EPE:

| system | EPE | bad-2 | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|
| direct | **1.54059** | 19.5962 | 1.47761 | 0.022412 | 0.77927 |
| range-at-all | 1.54121 | **19.5925** | **1.47667** | **0.022409** | **0.77848** |

Dataset 8 EPE improves from 1.12443 to 1.12251, while dataset 9 worsens from
1.95675 to 1.95992. Recurrent range shaping is therefore a strong
in-distribution mechanism but not a cross-dataset EPE solution.

The final-output range-motion-surface model remains the more transferable
candidate: it improves all five aggregate metrics, both dataset-level EPE
aggregates, and six of eight keyframes, but its EPE margin is only 0.16%.
