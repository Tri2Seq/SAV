# CUT3R Direct-Transplant Refinement: Round 2

## Problem Anchor

> We need to determine whether an official persistent 3D video encoder,
> transplanted without altering its learned internals, materially improves
> endoscopic stereo correspondence over the released VDA frontend, and
> whether any improvement specifically requires carrying CUT3R history.

This is a bounded engineering screen. Direct CUT3R replacement is not claimed
as the doctoral contribution. A failure closes the branch. A success only
authorizes a later, endoscopy-specific and separately controlled contribution.

## Fixed Artifacts and Execution

- SAV source: commit `176f064d37fcacc1af348442328e8491b87f580e`.
- SAV initialization: `checkpoints/StereoAnyVideo_MIX.pth`.
- CUT3R source: official commit
  `8bc15dc92a6d7fd92920b4ec81540d3dec7d3ecf`.
- CUT3R weights: official `cut3r_512_dpt_4_64.pth`.
- CUT3R execution: FP32 with official CUDA RoPE.
- The sole external patch changes deprecated CUDA dispatch
  `tokens.type()` to `tokens.scalar_type()`; kernel math is unchanged.
- External CUT3R parameters are frozen, detached, excluded from optimizer
  groups and SAV checkpoints, and loaded separately at inference.

## Sole Feature Interface

The feature is the post-ReLU 128-channel pre-input to
`downstream_head.dpt_self.head[4]`, named the **self-pointmap DPT latent**.
The observation hook must leave official point-map outputs bit-identical.
No point map, confidence, alternate hook, projector, normalization layer, or
fusion path may replace it after results are observed.

## Exact Preprocessing and Spatial Contract

Let the SAV canvas be `H x W`, with uint8-equivalent RGB obtained by undoing
ImageNet normalization, clamping to `[0,1]`, multiplying by 255, and
rounding to nearest integer.

1. Set `S=max(H,W)`, `Wr=round(W*512/S)`, and `Hr=round(H*512/S)`, using
   Python's integer `round` behavior exactly.
2. Resize the PIL RGB image to `(Wr,Hr)` with Lanczos when `S>512`, otherwise
   bicubic, exactly as CUT3R `_resize_pil_image`.
3. Set `cx=Wr//2`, `cy=Hr//2`,
   `halfw=((2*cx)//16)*8`, and `halfh=((2*cy)//16)*8`.
   Use crop box `(x0,y0,x1,y1)=(cx-halfw,cy-halfh,cx+halfw,cy+halfh)`.
   The pilot inputs are nonsquare; encountering the official square-image
   special case is a pre-training kill condition rather than an implicit
   float crop.
4. Apply official `ToTensor` and `Normalize(mean=.5,std=.5)`, producing the
   required CUT3R input in `[-1,1]`.
5. Capture the `Hc x Wc` self-pointmap DPT latent.
6. Map output pixel center `(xo+.5,yo+.5)` directly to cropped-latent
   coordinates

   `xc=(xo+.5)*Wr/W-.5-x0`,
   `yc=(yo+.5)*Hr/H-.5-y0`.

   Convert these coordinates to the `align_corners=False` normalized grid
   and call `grid_sample` once with bilinear interpolation and
   `padding_mode="border"`. This is declared border padding, not crop
   inversion or feature recovery.
7. Generate validity from the same grid by sampling an all-ones cropped mask
   with zero padding. A pixel is valid only when the sampled value is at least
   `1-1e-6`. Erode this mask once in input coordinates with a fixed 4x4
   all-valid footprint before metric aggregation.
8. Apply the trainable `Conv2d(128,32,kernel_size=4,stride=4)`.

The tensor presented to CUT3R is audited against the official PIL path on
eight fixed real SCARED frames spanning portrait/landscape and odd/even
dimensions. Because runtime uses the same PIL resize/crop primitives, the
frozen tolerance is maximum error `0` and mean error `0`. Shape, crop box,
and normalized tensor must be bit-identical.

For the widened-VDA control, take the released 32-channel VDA latent on the
`H x W` canvas, sample it into the exact CUT3R crop grid, then map it back with
the same affine grid, validity construction, interpolation, and border
padding before repeating channels. This deliberately matches CUT3R's spatial
operator and boundary effect.

Both full-canvas and common-valid-ROI metrics are reported. The primary gate
must pass independently on both domains.

## Four Independent Branches

All branches use seed 0, separate model and optimizer objects, the same SAV
checkpoint, data order, loss, and training manifest.

1. **Native VDA:** released 32-channel VDA latent and released
   `32->32` stride-4 attachment.
2. **Spatially matched widened VDA:** the common spatial round trip, four
   repeated channel groups, and a `128->32` attachment.
3. **CUT3R stateful:** official carried global state and pose memory over the
   five-frame monocular sequence.
4. **CUT3R reset-history:** frame zero is official. For every `i>0`, keep
   the official later-frame decoder and pose-retriever path, but explicitly
   pass cloned `init_state_feat`, fixed `state_pos`, and cloned `init_mem`.
   Discard the returned state and memory. Never use `view["reset"]`.

Let released native attachment parameters be `(W,b)`. Initialize every
widened attachment as

`W128[:,32g:32(g+1)] = W/4` for `g=0,1,2,3`, and `b128=b`.

Before training, assert that the widened VDA output equals the native
attachment output within maximum absolute error `1e-6` when the spatial
round trip is bypassed. Record identical initial attachment SHA256 hashes for
branches 2--4. Separate processes, output directories, parameter storage
pointers, and empty optimizer states prohibit sharing.

## State-Intervention Assertions

- Stateful and reset-history first-frame latents are bit-identical.
- Both branches receive bit-identical `feat_i`, `pos_i`, and `shape_i`.
- Every reset later frame has `i>0`, cloned `init_state_feat`, fixed
  `state_pos`, and cloned `init_mem`.
- Its pose feature is bit-identical to
  `pose_retriever.inquire(global_img_feat_i, init_mem)`.
- Returned reset-history state and memory are never reused.
- Stateful wrapper latents match an unmodified official five-frame forward.
- Reversing independent left/right call order leaves each view's latents
  bit-identical.

The intervention identifies the joint effect of carried global state plus
pose memory. It does not attribute the effect to either component alone.

## Frozen Training and Evaluation Manifest

- Training split: the archived 16 sequences from d1--d5 in
  `splits/scared_video/backbone_pilot_train_d1_d5.txt`.
- Development clips: d3k3, d4k3, d5k1 only.
- Crop: `192 x 320`; sequence length: 5; batch size: 1.
- Steps: 200; checkpoints: 50, 100, 150, 200.
- Optimizer: AdamW, LR `3e-5`, weight decay `1e-5`; no scheduler.
- SAV updates: 6 during training, 20 during evaluation.
- Loss: existing supervised sequence loss only.
- Evaluation: 20 frames per clip in non-overlapping five-frame windows,
  input height 256, native-resolution GT, equal-sequence macro.
- Precision: CUT3R FP32; existing SAV path follows the matched pilot setting.
- Source, environment, checkpoint, split, and command hashes are written
  before launch.
- Uncertainty: 10,000 paired sequence/five-frame-block bootstrap draws with
  one frozen analysis seed; this describes evaluation sampling, not training
  seeds.

The fresh native VDA branch is a protocol sentinel. Its step-200 full-canvas
macro EPE must lie within 0.5% relative of the archived seed-0 value
`3.426924`; otherwise all four runs are invalidated and diagnosed without
changing the advancement thresholds.

## Primary Advancement Gate

On both full canvas and common valid ROI, stateful CUT3R must satisfy all:

1. Step-200 macro EPE is at least 7% below fresh native VDA.
2. EPE improves on at least two of three development clips.
3. Macro Bad2 and depth MAE both improve.
4. Step-150 macro EPE direction is positive.
5. Paired block-bootstrap 95% EPE-gain lower bound is above zero.
6. Macro EPE is at least 5% below spatially matched widened VDA.
7. EPE improves over widened VDA on at least two of three clips.

Reset-history cannot independently advance. Any failed condition closes the
branch without d6/d7, branch substitution, threshold revision, adapter rescue,
longer training, alternate features, LR changes, or added losses.

## History Mechanism Gate

This gate is evaluated only after the primary gate passes.

1. Stateful macro EPE is at least 5% below reset-history on both full canvas
   and valid ROI.
2. Stateful improves over reset-history on at least two of three clips in
   both domains.
3. Evaluate the stateful-trained SAV checkpoint with CUT3R switched to the
   reset-history intervention. Define

   `g_state=(E_vda-E_state)/E_vda`,
   `g_switch=(E_vda-E_switched)/E_vda`, and
   `erasure=1-g_switch/g_state`.

   The primary gate guarantees `g_state>0`. Require `erasure>=0.5` on both
   domains.

No epipolar probe is used as a hard gate: the DPT latent is not asserted to be
a stereo descriptor, and state intervention already tests the downstream
causal dependence directly.

## Kill Conditions

Stop before training for any hook/output mismatch, preprocessing audit
failure, spatial-contract mismatch, nonfinite or collapsed latent, state leak,
assertion failure, attachment-hash mismatch, shared optimizer state, external
weight in optimizer/checkpoint, square input, or VDA sentinel failure.

## Simplicity Check

The transplant adds one frozen official CUT3R forward, one observation hook,
one fixed spatial sampler, and the unavoidable 128-to-32 attachment. The
reset branch changes only whether official state and pose memory are carried.
No learned rescue module or new loss is introduced. Removing any of these
pieces would either make the tensor interface incompatible or destroy the
predeclared causal control.
