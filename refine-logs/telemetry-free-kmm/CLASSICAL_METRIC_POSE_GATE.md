# Classical Metric-Pose Feasibility Gate

## Purpose

Test whether framewise robot telemetry can be removed without sacrificing the
metric coordinate system needed by temporal memory. This is a diagnostic on
the allowed validation sequence `SCARED dataset6/keyframe1`; datasets8--9 are
not used. Ground-truth poses are used only to evaluate the estimate, never as
an input to it.

## Estimator

1. Detect and match SIFT features between the anchor left image and a later
   left image.
2. Lift anchor keypoints to metric 3D with the frozen LAS2-L anchor disparity
   and the fixed stereo calibration `(K, B)`.
3. Estimate the direct anchor-to-current transform with PnP-RANSAC.

The estimator receives images, frozen stereo disparity, and the one-time
stereo calibration. It does not receive robot pose, kinematics, optical flow,
or ground-truth depth.

## Results

| Offset | Matches | PnP inliers | Rotation error (deg) | Translation direction cosine | Translation scale ratio |
|---:|---:|---:|---:|---:|---:|
| 1  | 499 | 492 | 0.0840 | 0.8969 | 1.2684 |
| 6  | 416 | 400 | 0.1160 | 0.9960 | 0.9707 |
| 19 | 332 | 310 | 0.1948 | 0.9992 | 0.9627 |

For offsets 1/6/19, the predicted translation norms were respectively
0.3202/1.6085/5.3015 mm-equivalent coordinate units, versus ground-truth norms
0.2524/1.6570/5.5069. The long-offset estimates retain both direction and
metric scale.

## Decision

The feasibility gate passes: the stereo depth already supplies the metric
gauge that a monocular EndoDAV pose network lacks, and direct anchor-to-current
motion can be recovered without framewise telemetry.

This result also sets a stricter novelty and evaluation requirement. A learned
pose branch must not be presented as merely "adding PoseNet". It must either
improve robustness/coverage over metric RGB-D PnP in low-texture and specular
regions, or amortize that solver into a real-time stereo-conjugate estimator
while preserving its scale. Classical metric PnP is therefore a mandatory
baseline and a possible self-supervised teacher, not hidden implementation
machinery.
