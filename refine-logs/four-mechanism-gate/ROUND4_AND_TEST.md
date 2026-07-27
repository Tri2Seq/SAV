# Reliability Calibration and Dataset 8/9 Diagnostic

## Validation calibration

Adding inverse photometric-discrepancy weighting to the selected
range-motion-surface objective does not retain the surface interaction's gain.
The best tested combination reaches 4.1893 EPE, versus 4.1332 without the
photometric term. Photometric calibration is rejected.

## Dataset 8/9 video diagnostic

The frozen surface-shape candidate was then evaluated on the eight video
keyframes d8k0--3 and d9k0--3. These keyframes were used by earlier work and
are therefore a post-development diagnostic, not untouched confirmation.

| system | EPE | bad-2 | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|
| direct seed-0 adaptation | 1.54059 | 19.5962 | 1.47761 | 0.022412 | 0.77927 |
| range-motion-surface | **1.53806** | **19.5652** | **1.47567** | **0.022371** | **0.77864** |

Both dataset 8 and dataset 9 aggregates improve separately, and EPE improves
on six of eight keyframes. The EPE margin is only 0.16%; this confirms direction
but not a large algorithmic gap.

d8k4 and d9k4 each contain only one frame. SAV's video sliding-window inference
returns no prediction for a one-frame input. A clean re-extraction with
`scared_toolkit` at scale factor 128 produced left/right rectified images,
disparity PNGs, and calibration JSONs that are byte-identical to the existing
processed files for both keyframes. The one-frame status is intrinsic to the
source release, not a processing failure. These keyframes are excluded from
video evaluation; repeating a frame would be an artificial static protocol.
