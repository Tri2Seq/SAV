# Round 1 Reviewer Decision

**Verdict: REFINE, 8.93/10. Implementation is not authorized.**

The conceptual design is closed. Two execution details remain:

1. Because each initializer disparity is `[T,1,256,320]`, use channel
   concatenation, not stacking, to produce `[T,2,256,320]`.
2. Nonfinite predictions may not remove their own difficult pixels. Any
   nonfinite output on a GT-valid pixel fails the screen; otherwise the sole
   common mask is the frozen GT-valid mask.

Also state the A100 FoundationStereo autocast dtype explicitly. No new branch,
data, metric, or gate is needed.

