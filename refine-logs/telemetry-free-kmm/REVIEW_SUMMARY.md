# Review Summary

## Score Evolution

| Round | Overall | Verdict | Main change |
|---:|---:|---|---|
| 1 | 5.9 | RETHINK | Removed monocular-scale and task-vector drift; required a metric pose audit. |
| 2 | 6.5 | REVISE | Demoted stereo conjugacy; exposed four-view and common-mode weaknesses. |
| 3 | 6.5 | REVISE | Replaced speculative PoseNet scale learning with a measured metric solver. |
| 4 | 7.5 | REVISE | All-d6 positive result, real-time module, and gauge-equivariance mechanism. |
| 5 | 7.7 | REVISE | Telemetry critique resolved; gauge causality demoted after GT-anchor warning. |

## Stable Reviewer Consensus

- Fixed stereo calibration is legitimate and necessary for millimetre depth;
  framewise robot telemetry is not.
- Flex/SCARED task directions and universal cross-device claims must remain
  deleted.
- EndoDAV pose gives a useful temporal lesson but its monocular scale and learned
  intrinsics do not transfer directly.
- Direct predicted-geometry PnP is the closest and strongest baseline, not SAV
  frame accuracy or a monocular model.
- The automatic route genuinely removes telemetry and retains nearly all
  kinematic-reference downstream gain on dataset6.
- A PoseNet/student would add complexity without a measured need.
- Uniform geometry/motion scale equivariance is exact, but it is not yet the
  established cause of the real PnP/robot difference.
- The strongest current paper is a focused telemetry-free metric stereo-memory
  system with formal robustness analysis and honest validation boundaries.

## Remaining Evidence Gap

The final score is limited by dataset6-only development evidence, historical
full-system exposure of existing cohorts, unresolved mechanism attribution,
missing integrated streaming timing, and modest novelty of individual
components. These require confirmation and causal controls, not more modules.
