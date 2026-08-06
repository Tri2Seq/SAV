# Novelty Check: Binocular Disparity Transport

## Overall Assessment

- **Score:** 3.5/10
- **Recommendation:** CAUTION
- The geometry is useful but not a new representation. It may support a
  module or thesis chapter only if it yields a large controlled gain.

## Claims

| Claim | Novelty | Closest prior |
|---|---|---|
| `d_t=d_s+u_L-u_R` for corresponding points | LOW | scene flow; Flow2Stereo (CVPR 2020) |
| Four-path stereo-temporal loop loss/confidence | LOW | Sellent et al. (ICIP 2010); Lai et al. (CVPR 2019); Flow2Stereo |
| Warp adjacent disparity into a video stereo model | LOW | StereoDiffusion (MICCAI 2024); BiDAStabilizer (ECCV 2024) |
| Full disparity-distribution push-forward with two-flow uncertainty and an outlier component | MEDIUM | probabilistic temporal stereo and CRF/filtering work |
| Endoscopic non-rigid/light-attached specialization | LOW-MEDIUM | StereoDiffusion; recent surgical depth-flow and spatiotemporal fusion work |

## Decisive Prior Art

- Classical scene flow explicitly represents optical flow plus disparity
  change and derives disparity change from left/right temporal flow.
- Flow2Stereo calls the four-image relation a quadrilateral constraint and
  already uses forward/backward confidence masks.
- BiDAStereo aligns neighboring stereo features and propagates disparity
  using optical flow.
- StereoDiffusion uses flow-warped previous disparity as a refinement prior
  specifically for minimally invasive surgery.
- Recent surgical depth-flow work combines cyclic regularity, cross-view
  consistency, and brightness/specularity handling.

## Remaining Defensible Delta

The only potentially distinct version transports a complete source
disparity distribution through distributions over both left and right flow,
propagates visibility/outlier uncertainty, and combines it conservatively
with the current stereo distribution. Without calibration and conditional
independence it must be described as a weighted log-opinion pool, not a
Bayesian posterior.

The physical risk is fundamental: the identity applies to the same material
surface point, whereas attached illumination and specularities can cause
optical flow to track a moving highlight. Cycle closure also does not imply
correctness because shared biases can close consistently.

