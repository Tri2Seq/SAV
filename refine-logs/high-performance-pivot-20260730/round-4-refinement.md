# Final Candidate Before Round 5: Endoscopic Candidate-Field Recalibration

## Empirical Thesis

Promoted SAV already predicts a same-time local candidate field containing
substantially better disparities on every d8/d9 clip, but its natural-video
27-way temporal convex mask does not select those candidates correctly after
endoscopic domain transfer.

This is an empirically grounded bottleneck statement, not yet a novelty
claim.

## Stage 0

For each half-resolution query, construct the nine actual current-time 3x3
coarse disparity candidates in native-pixel units. With frozen SAV features,
compare:

- quarter-resolution descriptor top-1/soft selection;
- half-resolution `BasicEncoder.layer1` top-1/soft selection;
- cross-scale score disagreement as a diagnostic only.

All selectors use identical candidates, invalid-coordinate masks, and
reconstruction. Proceed only if half-resolution evidence gives at least 3%
macro EPE improvement, no Bad1/Bad2 regression, and gains on at least 6/8
clips.

## Direct Baseline

Freeze all SAV tensors except the existing `mask3d` predictor and retrain:

- the native 27-candidate mask;
- the same-time nine-candidate mask.

This determines whether ordinary domain recalibration is sufficient. It is
the primary baseline for any later learned high-resolution selector.

## Claim Discipline

The disparity-transport and cross-resolution-innovation novelty claims are
abandoned following independent checks. If a learned high-resolution
selector is later justified, its claim must be based on a mechanism and
controlled gain not yet established here.

The unchanged performance gate is EPE at most `1.356892`, improved Bad1 and
Bad2, and all-three wins on at least 6/8 clips. A PhD-level claim additionally
requires locked clip/device generalization and a new mechanism that survives
fresh novelty review.

