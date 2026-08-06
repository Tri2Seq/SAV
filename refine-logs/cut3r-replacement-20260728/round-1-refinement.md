# CUT3R Direct-Transplant Refinement

## Status

This is a bounded engineering screen, not the central thesis claim. It tests
whether a mature persistent 3D model supplies materially better geometry
features to SAV. No d6/d7 or external cohort is authorized at this stage.

## Fixed External Artifact

- Source: official CUT3R commit
  `8bc15dc92a6d7fd92920b4ec81540d3dec7d3ecf`.
- Checkpoint: official final `cut3r_512_dpt_4_64.pth`.
- Model: 512-pixel DPT checkpoint trained for 4--64 views.
- Execution: official FP32 model and CUDA RoPE.
- Compatibility patch: replace deprecated CUDA dispatch argument
  `tokens.type()` with `tokens.scalar_type()`. This changes the build API,
  not the kernel math.
- Frozen external parameters are detached and absent from SAV optimizer
  groups, state dictionaries, and saved checkpoints.

## Feature Contract

The sole CUT3R feature is the post-ReLU 128-channel input to the final
1x1 convolution of the official self-pointmap DPT head:

`downstream_head.dpt_self.head[4]` pre-input.

It is named the **self-pointmap DPT latent**. It is not described as a stereo
descriptor, state tensor, or intrinsic superior representation.

The hook is observation-only. In a smoke test, official point maps with and
without the hook must be bit-identical.

## Spatial Contract

For an SAV input of height `H` and width `W`:

1. Undo ImageNet normalization and clamp RGB to `[0, 1]`.
2. Resize the long edge to 512 while preserving aspect ratio, using official
   bicubic upsampling or Lanczos downsampling.
3. Center-crop each resized dimension down to the nearest multiple of 16,
   recording integer top, bottom, left, and right crop widths.
4. Run frozen CUT3R on the cropped tensor.
5. Capture the full-resolution 128-channel DPT latent.
6. Restore the resized canvas with nearest-border replication only in the
   objectively cropped border pixels.
7. Bilinearly resize the restored latent to `(H, W)`.
8. Apply `Conv2d(128, 32, kernel_size=4, stride=4)`.

The valid-region audit compares tensor preprocessing with the official PIL
loader and records maximum/mean RGB error. Feature and output comparisons are
reported both on the full image and on the inverse-mapped uncropped region.
No stretch-only preprocessing, hidden padding, or post-observation remapping
change is permitted.

## Four Frozen Branches

All branches start from the same released SAV checkpoint and train for one
seed under the same 200-step d1--d5 split, data order, optimizer, and loss.
All are freshly trained in this manifest.

1. **Native VDA baseline.** Released 32-channel feature and released
   `32->32` stride-4 convolution.
2. **Widened-attachment VDA control.** Repeat the released VDA feature four
   times along channels, then apply `128->32` stride-4 convolution.
3. **Primary CUT3R stateful.** Official persistent CUT3R state over each
   five-frame monocular left or right sequence, self-pointmap DPT latent, then
   the same `128->32` convolution.
4. **CUT3R position-matched reset-state.** Frame zero follows the official
   first-frame path. Each later frame keeps `i>0` and therefore the official
   pose-retriever pathway, but receives cloned initial `state_feat` and
   `init_mem`; returned state and memory are discarded before the next frame.

State is initialized independently for every SAV call and separately for left
and right sequences. Batch size is one. Assertions prohibit state sharing
between views, samples, or windows.

The two widened convolutions have identical shape, use a single explicitly
seeded CPU initializer tensor, and assert bit-identical initial weights and
biases before training. This control matches attachment wiring and nominal
parameter count, but not CUT3R's effective feature rank; no intrinsic
representation claim follows from it.

## State-Ablation Assertions

- Stateful and reset-state first-frame latents are bit-identical.
- For later reset-state frames, `i>0` is asserted at the decoder call.
- Reset-state receives tensors bit-identical to the saved initial
  `state_feat/mem` on every later frame.
- Returned reset-state updates are never reused.
- Stateful wrapper latents match latents captured from an unmodified official
  forward on the same five images.
- Left/right call order reversal leaves each view's latents bit-identical.

## Feasibility Evidence

Official CUT3R strictly loads all checkpoint keys. On five real SCARED d1k1
frames preprocessed from `1280x1024` to `512x400`, the FP32 forward takes
1.211 seconds and peaks at 3.993 GiB on an A100. All five DPT latents and
official point maps are finite.

## Development Protocol

- Train: the previously frozen 16 sequences from d1--d5.
- Development: d3k3, d4k3, d5k1.
- Steps: 200; checkpoint at 50, 100, 150, 200.
- Seed: 0 only.
- Training crop: existing matched SAV protocol.
- Evaluation: 20 frames, non-overlapping `T=5`, input height 256, 20 SAV
  update iterations, native-resolution GT, equal-sequence macro.
- Uncertainty: 10,000 paired sequence/five-frame-block bootstrap draws with a
  frozen analysis seed. This quantifies evaluation sampling only.

## Primary Advancement Gate

The official stateful CUT3R branch advances only if all conditions hold:

1. Step-200 macro EPE is at least 7% lower than freshly trained native VDA.
2. EPE improves on at least 2/3 development clips.
3. Macro Bad2 and depth MAE both improve.
4. Step-150 macro EPE direction is positive.
5. The paired block-bootstrap 95% EPE-gain lower bound is above zero.
6. Stateful CUT3R beats widened-attachment VDA by at least 5% macro EPE.
7. Stateful CUT3R beats widened VDA on at least 2/3 clips.

Reset-state cannot independently advance. Failure of any primary condition
closes CUT3R without d6/d7, branch substitution, threshold revision, adapter
rescue, longer training, or learning-rate changes.

## Mechanism Gate

A persistent-state mechanism is considered only if the primary gate passes
and all conditions hold:

1. Stateful beats position-matched reset-state by at least 5% macro EPE.
2. Stateful improves over reset-state on at least 2/3 clips.
3. Switching the stateful-trained checkpoint to reset-state inference erases
   at least half of its VDA-relative gain.
4. A training-only normalized epipolar probe favors stateful over reset-state.

If the primary gate passes but the mechanism gate fails, the result is an
operational engineering replacement only.

## Kill Conditions

Stop before training for any hook/output mismatch, ambiguous inverse spatial
mapping, non-finite or collapsed features, state leakage, mismatched widened
initializers, external parameters in optimizer/checkpoint, or failure of the
fresh VDA branch to reproduce the matched protocol.

No normalization, projector, fusion module, point-map output channel,
alternative hook, BF16 path, or hyperparameter sweep may be introduced after
development results are observed.
