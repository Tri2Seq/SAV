# Round 1: Frozen FoundationStereo-to-SAV Warm-Start Screen

## Scope

This frozen engineering screen asks whether an official stereo-specific
spatial solution places released SAV's temporal fine-scale refiner in a
materially better accuracy basin. It is not an efficiency, novelty, or final
method claim. Passing licenses only result-to-claim review and a separate
single-model evidence-transfer proposal. No training is authorized.

## Immutable Artifacts and Data

- FoundationStereo commit:
  `6e8806816b533e4d13ddbb95ffa907b797060a62`.
- ViT-small checkpoint SHA-256:
  `8d7850b9dc68d1366722a02a39745704b1db41471211be6abd93ef463727e6be`.
- Adjacent official config: `max_disp=416`, `valid_iters=32`,
  `mixed_precision=true`, `vit_size=vits`.
- Released SAV checkpoint SHA-256:
  `04a56e5ccc9694429ae1c5f26ff3e926c8e4fb475d06efeb36a10d651422da6a`.
- First 20 frames of training-only `d1_k1`, `d2_k1`, `d5_k2`; RGB
  256x320; four non-overlapping T=5 windows. No d8/d9.

## Exact Flow and Numerical Contract

Official FoundationStereo receives RGB float32 `[0,255]` at 256x320. Both
dimensions are divisible by 32, so the official `InputPadder` must report
exact padding `[0,0,0,0]`. FP32 weights run under the official enabled CUDA
autocast path. After 32 iterations and official no-op unpadding, its output is
positive full-resolution disparity `d_f` in 256x320 input pixels.

The only warm-start tensor is:

`flow_init_full = stack([d_f, zeros_like(d_f)], channel=1)`.

The unchanged SAV core computes:

`flow_1/4 = 0.25 * bilinear(flow_init_full, size=(64,80),
align_corners=True)`.

AAPC then uses `coords - flow`; therefore positive full-resolution disparity
samples right evidence at `x_r = x_l - d_f/4` on the 64x80 grid. A synthetic
ramp test must verify this sign and scale before inference.

SAV core output is signed `flow_up[:,0]`, whereas released evaluation reports
its magnitude. Every SAV branch therefore freezes the released convention:

`d_sav = abs(flow_up[:,0])`.

`sav_native` is scored with this value. Its detached value is the sole
initializer for `sav_to_sav`, again stacked as `[d_sav,0]`. Foundation output
is already nonnegative and is not rescaled, shifted, clipped, or calibrated.

FoundationStereo uses official mixed precision. Released SAV and all flow
conversion, scoring, and aggregation run float32 with SAV
`mixed_precision=False`. Both models are `eval`, frozen, and executed under
inference mode.

## Four Frozen Branches and Actual Work

1. `sav_native`: with `iters=12`, runs six updates at 1/16, six at 1/8, and
   twelve at 1/4, for 24 recurrent updates.
2. `foundation`: one independent FoundationStereo call per frame, 32 updates.
3. `foundation_to_sav`: FoundationStereo's 32-update result initializes a
   fresh SAV call that skips 1/16 and 1/8 and runs twelve 1/4 updates per T=5
   window.
4. `sav_to_sav`: detached `sav_native` initializes an otherwise identical
   fresh SAV call. Features, context, and hidden state are recomputed from
   scratch; only disparity is reused. It runs the same twelve 1/4 updates.

The branches are deliberately not FLOP-matched. Report Foundation initializer,
SAV initializer, fine-refiner, and end-to-end wall times separately. Results
can support only an accuracy/value statement, never an efficiency statement.
No blending, confidence gate, scale fitting, smoothing, iteration sweep,
fine-tuning, or learned component is allowed.

## Prelaunch and Provenance

Before any metric is computed or printed, write a manifest containing:

- script, source, config, checkpoint, and frame-list hashes;
- complete CLI, device, CUDA/PyTorch versions, dtype/autocast settings;
- the four-branch iteration table and every metric/gate formula;
- the exact flow sign, resize, scale, padding, and `abs` conventions.

Then verify:

1. both checkpoint loads are strict;
2. official Foundation preprocessing has zero padding at 256x320;
3. Foundation output is deterministic, finite, nonnegative, and
   `[T,1,256,320]`;
4. the synthetic ramp gives `x_r=x_l-d/4`;
5. every warm-start y channel is bitwise zero and x channel equals its
   contracted detached initializer;
6. the two warm-start branches enter the same fresh-SAV code path with twelve
   fine updates;
7. a complete four-branch T=5 run fits one A100 40GB, with time and memory
   recorded.

An implementation-equivalence error may be fixed only before metric output and
requires restarting the entire audit. Unresolved artifact, sign, determinism,
or OOM failure stops the screen.

## Metrics

The common mask for a frame is `GT > 0 AND all four predictions finite`; zero
or poor predictions are not removed. With signed error `e = prediction - GT`:

- `EPE = mean(abs(e))`;
- `bad-k = mean(abs(e) > k) * 100` for k in `{1,2,3}`;
- `bias = mean(e)`;
- `median_abs_error = median(abs(e))`.

Temporal change error uses only the four adjacent pairs inside each T=5
window. For the valid-mask intersection of a pair:

`TCE = mean(abs((prediction_t - prediction_t-1) -
                (GT_t - GT_t-1)))`.

Report frames and transitions, then average each window, four windows per
sequence, and three sequences with equal weights.

## Advancement Gate

`foundation_to_sav` advances only if all hold:

1. macro EPE is at least 5% below `sav_native`;
2. macro bad-2 is strictly below native and
   `TCE_foundation_to_sav <= 1.01 * TCE_sav_native`;
3. on the same at least two of three sequences, its EPE is strictly below both
   `sav_native` and `sav_to_sav`;
4. macro EPE is at least 3% below `sav_to_sav`;
5. macro EPE is strictly below standalone `foundation`.

Failure closes only the fixed small checkpoint, 32-update Foundation,
canonical-resolution `[d,0]` interface, and 12-update SAV fine-refinement
composition. It prohibits training, blending, gating, scale calibration,
iteration rescue, and d8/d9. Passing still prohibits training and returns for
review.

