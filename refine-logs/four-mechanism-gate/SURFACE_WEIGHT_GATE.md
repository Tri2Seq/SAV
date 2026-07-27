# Surface Strength Gate

The selected range-motion-surface objective was retrained from the released
checkpoint at four additional surface-gradient weights. All runs use seed 0,
500 updates, and identical data order.

| surface weight | EPE | bad-2 | depth MAE | AbsRel | DTCE |
|---:|---:|---:|---:|---:|---:|
| 0.0625 | 4.1428 | 47.2031 | 2.6520 | 0.04814 | 0.81453 |
| 0.125 | 4.1616 | 47.1903 | 2.6600 | 0.04832 | 0.81481 |
| **0.25** | **4.1332** | 47.1629 | **2.6428** | **0.04793** | **0.81441** |
| 0.5 | 4.1502 | **47.1459** | 2.6551 | 0.04818 | 0.81467 |
| 1.0 | 4.2488 | 48.3069 | 2.7621 | 0.05012 | 0.81496 |

The response is non-monotonic and 0.25 remains the best composite setting.
Scalar tuning stops here. The next gate changes the geometric representation:
multi-scale disparity slope, log-disparity slope, inverse-disparity slope, and
second-order curvature.
