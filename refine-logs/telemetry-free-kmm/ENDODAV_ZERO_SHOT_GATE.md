# EndoDAV released-pose zero-shot gate

Date: 2026-08-02

The released `ckpts/weights_2/{pose_encoder,pose,intrinsics_head}.pth` were
evaluated without modification on the 19 adjacent pairs of SCARED d6k1. Images
were resized to the released default 320x256 resolution and concatenated in the
same `[frame i+1, frame i]` order as `evaluate_pose_video.py`. Relative pose
ground truth was read from `frame_data.tar.gz` and formed as
`pose[i+1] @ inv(pose[i])` following EndoDAV's evaluator.

## Result

- mean/median/p90 rotation error: 0.1121 / 0.1139 / 0.1510 degrees
- mean/median/p90 predicted translation norm: 8.38e-5 / 8.39e-5 / 1.00e-4
- mean/median/p90 GT translation norm: 0.2941 / 0.2895 / 0.3323
- mean/median/p90 translation-direction cosine: 0.2387 / 0.2847 / 0.3536
- median predicted/GT translation-norm ratio: 2.7728e-4
- predicted first-pair intrinsics at 320x256: fx=356.17, fy=288.86,
  cx=131.39, cy=167.50
- actual resized rectified intrinsics: fx=271.69, fy=271.69,
  cx=159.00, cy=128.07

## Gate interpretation

The released pose prior contains useful rotation and translation-direction
information, but its monocular translation scale is unusable for metric KMM and
its learned intrinsics do not transfer accurately to this rig. The correct
route is therefore to retain fixed stereo calibration and adapt the pose model
with metric stereo-depth consistency. Direct checkpoint transplantation and a
calibration-free claim are both rejected.
