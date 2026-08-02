# Frozen Left Metric-PnP Pilot Specification

This specification records the solver that produced the first all-dataset6
downstream result. It is a fixed Stage-0 pilot, not a claim that its parameters
were selected before any observation.

## Inputs and Geometry

- Rectified SCARED left images, first 20 temporally ordered frames.
- Frozen LAS2-L disparity at frame 0 only, at 640x512.
- `P1` and `P2` from the sequence `stereo_calib.json`.
- Images are resized to the disparity resolution. `fx,cx` are multiplied by
  `width/native_width`; `fy,cy` by `height/native_height`. The KMM renderer
  derives the same two scales from actual dimensions; no manual scale is used.
- Metric depth is `(-P2[0,3] * width/native_width) / disparity`.
- Rectified images are treated as distortion-free; no distortion coefficients
  are passed to PnP.
- Every transform maps anchor left-camera coordinates directly to current
  left-camera coordinates. No temporal pose composition is used.

## Correspondence and Solver Parameters

- OpenCV SIFT with `nfeatures=4096`; all other detector parameters are OpenCV
  defaults.
- L2 brute-force 2-nearest-neighbour matching from anchor to current.
- Lowe ratio threshold: 0.75.
- No mutual-nearest-neighbour filter in this pilot.
- Anchor disparity is bilinearly sampled at subpixel SIFT coordinates. Matches
  with non-finite or non-positive anchor disparity are removed.
- `solvePnPRansac` with `SOLVEPNP_EPNP`, 1000 iterations, 2.0-pixel threshold,
  confidence 0.999, and minimum 12 inliers.
- OpenCV RANSAC RNG seed: 0.
- Accepted inliers are refined with `solvePnPRefineLM`.
- Frame 0 is the identity transform.
- Failed frames retain an identity placeholder but are marked `valid=false`;
  the KMM consumer refuses to run rather than silently using that placeholder.

## Saved Evidence

The compressed pose file records every transform, validity flag, raw match
count, RANSAC inlier count, median inlier reprojection error, positive-depth
fraction, inlier bounding-box coverage, source frame name, effective camera
matrix, original projection/rectification matrices, image/solver sizes, and a
JSON solver-parameter manifest. The full denominator includes descriptor and
PnP failures, and the consumer validates frame ordering.

## Pilot Runtime

The file-based CLI wall time is dominated by uncached image/artifact I/O and is
not the online measurement. After warm-up, in-memory SIFT detection, matching,
and PnP average 40.20 ms (24.88 FPS, p95 44.36 ms) on d6k1. PnP itself is about
2.4 ms in steady state. Together with the independently measured 0.639 ms CUDA
KMM renderer, the incremental motion-and-memory path is approximately 24.5 FPS.
See `RUNTIME_GATE.md`.
