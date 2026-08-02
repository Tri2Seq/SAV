# Kinematic Coordinate-Path Equivalence

## Purpose

Exclude the alternative explanation that automatic-pose KMM differs from the
kinematic reference because the two paths use different pose directions,
rectification placement, units, or floating-point transform order.

## Control

Robot poses are exported as direct rectified transforms

\[
T^{rect}_{0\to t}=R_1 T_t T_0^{-1}R_1^{-1}.
\]

They are passed through the same `.npz` and `--relative_pose_file` interface as
automatic PnP. D6k1 is rendered twice with identical anchor, current prediction,
innovation scale, and CUDA renderer: once from normal robot input and once from
the exported direct transforms.

## Implementation Lock

The robot path now constructs the same direct rectified transform before GPU
rendering instead of applying equivalent transforms in a different
multiplication order. The renderer derives `scale_x,scale_y` from actual
image/prediction dimensions, supports separate `fx,fy`, and validates pose-file
frame names.

## Result

- Maximum absolute disparity difference: **0.0 pixels**.
- Mean absolute disparity difference: **0.0 pixels**.
- All 20 arrays: **bitwise identical**.

The coordinate path is not an explanation for the automatic-versus-kinematic
result. Unified-path reruns preserve the automatic result and give the
kinematic reference 0.7151 EPE, 3.6697% Bad2, 1.0301 mm MAE, and 0.9217 mm DTCE.
