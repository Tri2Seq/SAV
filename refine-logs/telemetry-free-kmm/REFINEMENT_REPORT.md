# Refinement Report

## Initial Concern

The previous KMM result required framewise robot calibration/pose and was framed
through unsupported Flex/SCARED cross-device directions. A reviewer could fairly
argue that SAV needs only stereo images while the proposed system consumed
privileged telemetry.

## Final Resolution

- Created branch `research/telemetry-free-kmm`.
- Deleted the cross-device/task-direction narrative.
- Audited EndoDAV and rejected transferred monocular translation scale and
  learned intrinsics.
- Demonstrated label-free metric SIFT/PnP on permitted d6k1 offsets.
- Implemented automatic direct pose export and KMM consumption.
- Evaluated all four dataset6 videos: 76/76 automatic poses succeed and all four
  metrics improve on all four clips.
- Retained 92--109% of matched kinematic-reference gain.
- Proved robot/relative coordinate paths bitwise equivalent.
- Derived calibration scaling from dimensions and supported separate `fx,fy`.
- Added frame-order validation, solver/calibration provenance, positive-depth
  and spatial-support diagnostics.
- Verified exact scale equivariance under controlled disparity perturbations.
- Measured 24.5-FPS incremental motion-plus-memory throughput.
- Removed the unneeded PoseNet/student.
- Implemented exact LAS2-S per-frame fallback for invalid pose estimates.

## Scientific Reframing

The method is finalized as **Telemetry-Free Metric Memory via Direct Calibrated
Stereo Transport**. Predictor-gauge scale equivariance is retained as a theorem
and intervention result, but not claimed as the cause of real dataset6 gains
because the preliminary GT-anchor control does not support that attribution.

## Verification

- Python compilation passes for all four affected evaluation modules.
- Automatic and kinematic unified-path results reproduce the reported metrics.
- Robot path versus exported-relative path: bitwise identical over 20 frames.
- Injected invalid frame: output equals LAS2-S exactly; next valid frame uses
  memory.
- Dataset7 and datasets8--9 were not accessed in this refinement run.

## Next Gate

Freeze the method and run dataset7 once, then integrated streaming timing and
the small pose-sensitivity/mechanism control set. An independent calibrated
cohort is needed before claiming pristine full-system generalization.
