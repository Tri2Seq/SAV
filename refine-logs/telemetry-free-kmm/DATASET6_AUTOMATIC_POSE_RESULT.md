# Dataset6 Automatic-Pose KMM Result

## Protocol

- Selection/audit split only: SCARED dataset6, keyframes1--4, first 20 frames.
- Frozen LAS2-L anchor disparity and frozen LAS2-S current disparity.
- KMM innovation scale 0.75; `x/y` calibration scaling is derived from actual
  image and prediction dimensions.
- Automatic pose: the frozen left metric-PnP specification in `SOLVER_SPEC.md`.
- Oracle control: the same renderer, anchor, current prediction, and innovation
  scale with SCARED robot pose.
- No dataset7 or datasets8--9 data were used.
- Automatic and kinematic references use one direct rectified transform path;
  the exported-kinematic equivalence control is bitwise exact.

## Automatic Pose Coverage

All 76/76 estimated non-anchor poses succeeded; the four anchor frames are
fixed identities. At frame 19, the four clips
retained respectively 314/234/287/406 PnP inliers, with median inlier
reprojection errors 0.309/0.360/0.416/0.468 pixels.

## Macro Results

| Method | EPE (px) | Bad2 (%) | depth MAE (mm) | DTCE (mm) |
|---|---:|---:|---:|---:|
| LAS2-S current | 0.8897 | 7.7872 | 1.2737 | 1.0596 |
| Automatic-pose KMM | **0.7290** | **4.0433** | 1.0366 | **0.9088** |
| Kinematic-pose reference | 0.7151 | 3.6697 | **1.0301** | 0.9217 |

Automatic-pose KMM improves all four clips over the current-frame baseline on
all four metrics. Relative reductions are 18.1% EPE, 48.1% Bad2, 18.6% depth
MAE, and 14.2% DTCE.

## Kinematic-Gain Retention

Using `(baseline - automatic)/(baseline - kinematic)` on macro means:

| Metric | Kinematic-gain retention |
|---|---:|
| EPE | 92.0% |
| Bad2 | 90.9% |
| depth MAE | 97.3% |
| DTCE | 109.3% |

The automatic estimate slightly exceeds the robot-pose reference in macro DTCE;
this is reported as an empirical outcome of the fixed renderer/anchor rather
than evidence that its physical pose is more accurate.

## Decision

The Stage-0 prerequisite passes by a wide margin: external framewise pose is not
needed to retain the useful metric-memory effect. The deployable input contract
is now rectified stereo video plus one-time fixed rig calibration.

The in-memory estimator and CUDA renderer pass the 15-FPS incremental runtime
gate at approximately 24.5 FPS after warm-up. A learned pose student is therefore
not justified and is removed from the primary route. Dataset7 remains untouched
until the automatic solver and safety rules are frozen.
