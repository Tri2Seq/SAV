# Frozen FoundationStereo-to-SAV Warm-Start Screen

## Problem and Claim Boundary

Generic video/geometry latent replacement has now failed for StreamVGGT,
CUT3R, and full VGGT. The next test reuses a mature module that is trained for
the actual task: FoundationStereo supplies a frozen per-frame binocular
disparity, and released SAV supplies temporal recurrent refinement.

This is an engineering headroom screen, not a novelty claim. It asks whether a
strong stereo-specific spatial solution can place SAV's existing temporal
refiner in a materially better basin. Passing would license design of a
single-model, endoscope-specific evidence-transfer method. Failure closes the
direct warm-start composition without training.

## Frozen Artifacts

- FoundationStereo source:
  `/home/ubuntu/zhixingyuan/develop/sjx/Graduate/repos/FoundationStereo`,
  commit `6e8806816b533e4d13ddbb95ffa907b797060a62`.
- FoundationStereo checkpoint:
  `pretrained_models/11-33-40/model_best_bp2.pth`, SHA-256
  `8d7850b9dc68d1366722a02a39745704b1db41471211be6abd93ef463727e6be`.
- FoundationStereo configuration: adjacent `cfg.yaml`, ViT-small,
  `max_disp=416`, `valid_iters=32`, mixed precision.
- Released SAV checkpoint:
  `checkpoints/StereoAnyVideo_MIX.pth`, SHA-256
  `04a56e5ccc9694429ae1c5f26ff3e926c8e4fb475d06efeb36a10d651422da6a`.
- Data: first 20 frames of training-only `d1_k1`, `d2_k1`, `d5_k2`,
  canonical 256x320 RGB, non-overlapping T=5 SAV windows. No d8/d9.

## Branches

1. `sav_native`: released SAV with its native zero/coarse-to-fine
   initialization and 12 registered fine-scale iterations.
2. `foundation`: frozen FoundationStereo standalone, 32 iterations per frame.
3. `foundation_to_sav`: FoundationStereo disparity is converted to SAV flow
   `[d,0]` and passed through SAV's existing `flow_init` interface; SAV then
   runs the same 12 fine-scale iterations over each T=5 window.
4. `sav_to_sav`: detached `sav_native` disparity is converted to `[d,0]` and
   passed through the identical warm-start path. This controls for a second SAV
   refinement pass and for skipping the coarse cascades.

All parameters are frozen, `eval`, and under inference mode. No blending,
confidence gate, scale alignment, learned projector, output smoothing,
iteration sweep, or fine-tuning is permitted.

## Prelaunch

1. strict checkpoint loads and artifact/source/config hashes;
2. official FoundationStereo demo preprocessing reproduced exactly at
   256x320: RGB float32 `[0,255]`, divisibility-32 padding, official autocast,
   official unpadding;
3. FoundationStereo output is finite, nonnegative, shaped `[T,1,256,320]`,
   and deterministic;
4. SAV `flow_init` receives `[T,2,256,320]` with positive disparity in channel
   zero and exact zeros in channel one;
5. zero/sign synthetic coordinate audit verifies that positive `d` samples
   right evidence at `x-d`;
6. self warm-start and Foundation warm-start execute the identical SAV code
   path and 12 fine iterations;
7. one complete four-branch T=5 window fits an A100 40GB, with peak memory and
   wall time recorded.

An implementation-equivalence bug may be fixed only before metric output.
Artifact/sign/determinism/OOM failure stops the screen.

## Frozen Evaluation

Use the identical GT valid pixels for all branches. Report per-window and
per-sequence:

- EPE;
- bad-1, bad-2, and bad-3 percentages;
- signed bias and absolute median error;
- temporal disparity-change error on consecutive valid frame pairs.

Sequence means average four windows equally; the macro averages three sequences
equally. FoundationStereo is spatial-only, so temporal error is diagnostic.

## Advancement Gate

`foundation_to_sav` advances only if all conditions hold:

1. macro EPE is at least 5% lower than `sav_native`;
2. macro bad-2 is strictly lower and temporal change error is not more than 1%
   worse than `sav_native`;
3. EPE improves on at least two of three sequences;
4. macro EPE is at least 3% lower than `sav_to_sav`, identifying value from the
   external stereo solution rather than merely a second SAV pass;
5. it is strictly better in EPE than standalone `foundation`.

Failure prohibits direct composition training, reliability gating, blending,
scale calibration, iteration tuning, and d8/d9 access. Passing does not
authorize training; it returns for result-to-claim review and a separate
single-model transfer proposal.

