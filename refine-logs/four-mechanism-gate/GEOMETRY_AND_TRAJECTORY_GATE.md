# Surface Geometry and Checkpoint-Trajectory Gate

## Surface coordinates

None of the richer coordinates exceeds the selected single-scale disparity
slope at 4.1332 EPE:

| representation | EPE | bad-2 | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|
| single-scale disparity slope | **4.1332** | 47.1629 | **2.6428** | **0.04793** | 0.81441 |
| multi-scale disparity slope | 4.1820 | 47.3353 | 2.6636 | 0.04835 | 0.81504 |
| multi-scale log-disparity | 4.1470 | **47.1474** | 2.6532 | 0.04815 | 0.81457 |
| multi-scale inverse-disparity | 4.1444 | 47.1891 | 2.6481 | 0.04805 | **0.81406** |
| slope plus curvature | 4.1421 | 47.2651 | 2.6524 | 0.04812 | 0.81421 |

The richer coordinates are rejected for the main EPE claim.

## Training trajectory

The selected mechanism's step-400 checkpoint is better on bad-2, depth MAE,
AbsRel, and DTCE, while step 500 is better on EPE. Their equal weight average
is a single model with 4.0953 EPE, 46.5625% bad-2, 2.5552 mm depth MAE,
0.04640 AbsRel, and 0.81420 mm DTCE on held development. Including earlier
checkpoints is strongly negative.

On dataset 8/9 k0--3, the 400/500 average reaches 1.53878 EPE and does not beat
the single step-500 mechanism at 1.53806. Checkpoint averaging is retained as
an engineering control, not the primary method.
