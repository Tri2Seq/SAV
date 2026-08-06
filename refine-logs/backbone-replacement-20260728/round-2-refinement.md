# Second Refinement: Position-Matched Cache Ablation

## Narrowed Thesis

The only mechanism considered in this pilot is:

> Accumulated preceding-frame StreamVGGT K/V context improves the epipolar
> separability of the official 32-channel DPT activation and thereby improves
> SAV disparity.

The pinned code does not use `past_frame_idx` in its positional encoding.
Therefore this pilot makes no claim about chronological-order sensitivity and
contains no shuffled-history experiment.

## Corrected Immutable Artifacts

- Source commit:
  `05682bcb05683c4c71522e9cb618fc8ca349063c`.
- Immutable checkpoint:
  `https://huggingface.co/lch01/StreamVGGT/resolve/f9ba55b1955bc4f34337c51142158a9aa2862c7f/model.safetensors`.
- Checkpoint bytes: `5,026,367,224`.
- Checkpoint SHA-256:
  `0ef9e440589da4f60445b463aec2174321ecc070cfe7939b14150e2bb0a5ed29`.
- License: CC-BY-NC-SA-4.0.
- Governing source hashes:
  - `aggregator.py`:
    `3cf86125bdeb0d54a48c3c39d336bdfd37b0bc3c7388c18e20d390f700b0da20`
  - `attention.py`:
    `9e93c86005709195cc54da2cc417c1edcdcd7b32d3ad0b2427c27b8085df917b`
  - `dpt_head.py`:
    `1527cfcf1583f3ac3e1da4bc7643d40441ec8b792faad3aee3d828ea62433a12`

Torch bicubic resize with antialiasing is explicitly a tensor analogue of the
official PIL bicubic preprocessing, not asserted to be pixel-identical. A
one-time maximum/mean discrepancy test on the same uint8 training image is
recorded before training.

## Strict Transplant Procedure

1. Construct the released VDA-based SAV and strict-load
   `StereoAnyVideo_MIX.pth`.
2. Hash every loaded SAV tensor and retain the ordinary VDA module solely for
   checkpoint compatibility.
3. Attach the frozen StreamVGGT producer as a non-serialized external module.
   It is always on the same GPU, always in eval mode, and is absent from
   `model.parameters()`, optimizer groups, and SAV checkpoints.
4. Strict-load all 1,797 StreamVGGT safetensor keys before removing unused
   camera, point, and track heads.
5. Assert that all retained SAV tensors still equal the released checkpoint and
   that no external parameter ID occurs in the optimizer.

All calls assert `B=1`. Left and right call the producer separately; cache is a
local variable and cannot cross calls.

## Exact State Controls

The official aggregator couples cache presence to two learned special-token
roles: one token for the first frame and another for later frames. The wrapper
separates these factors without adding trainable parameters.

### Ordered

Use official incremental inference exactly: first frame uses first-frame tokens
and empty cache; later frames use later-frame tokens plus all prior K/V.

### Position-Matched No-History

Frame zero uses official first-frame tokens and no cache. For every later frame,
the wrapper supplies the learned later-frame camera/register token values but
calls all global blocks with no prior K/V. The implementation temporarily
substitutes the frozen first token slots with exact copies of the frozen later
token slots under `no_grad`, restores them in `finally`, and asserts bitwise
restoration. Thus the current image, feature hook, weights, token role, and
frame index are matched; only preceding-frame K/V is absent.

### Official Singleton

Every frame is an independent official one-frame call with first-frame tokens.
This branch quantifies the special-token confound and is not the primary
mechanism control.

The four GPU jobs are:

| GPU | Branch |
|---:|---|
| 0 | VDA-S matched baseline |
| 1 | StreamVGGT ordered |
| 2 | StreamVGGT position-matched no-history |
| 3 | StreamVGGT official singleton |

After training, the GPU-1 ordered SAV checkpoint is also evaluated with the
position-matched no-history producer. This paired inference intervention uses
identical SAV weights and directly tests whether the winning system depends on
cached context.

## Required Equivalence and Feasibility Tests

Before launching training:

1. hook installation/removal changes official final depth output by exactly
   zero;
2. wrapper ordered features match features captured from official
   `StreamVGGT.inference` at all five frames within frozen tolerance
   `max_abs <= 1e-5`, `mean_abs <= 1e-7`;
3. first-frame outputs are identical across ordered, matched no-history, and
   singleton;
4. frozen special tokens are bitwise identical before and after matched
   no-history;
5. all output features are finite, `[1,5,32,H,W]`, spatially non-degenerate,
   and detached;
6. full SAV forward/backward at batch one fits A100 40GB and records peak
   allocated memory and wall time;
7. one left call followed by one right call produces the same right output as a
   fresh right-only call, proving cache isolation.

## Branch-Specific Data Firewall

The project has previously inspected d6/d7 and d8/d9 in other research
branches. They are not globally unseen. For this branch:

- training uses the 16 d1--d5 sequences in
  `splits/scared_video/backbone_pilot_train_d1_d5.txt`;
- split SHA-256 is
  `07eb13d9858ea372037ad60e139f8724fb13dbcc691a43c0f1ba6126d7f0d057`;
- d3k3/d4k3/d5k1 are development selection;
- all ten d6/d7 keyframes are branch-locked internal confirmation;
- d8/d9 and DRENDS are previously used external evaluation and remain outside
  this screening stage.

Before development evaluation, freeze a manifest with source/checkpoint/split
hashes, branch definitions, SAV checkpoint hash, metric-code hash, training
configuration, and timestamp.

## Metrics and Uncertainty

All headline metrics are equal-sequence macro averages. EPE is primary; Bad2
and metric-depth MAE are required directional metrics; AbsRel and DTCE are
reported only.

For evaluation sampling uncertainty, use 2,000 paired bootstrap replicates:
resample sequences with replacement, then resample contiguous five-frame blocks
within each selected sequence. The five-frame block length is fixed from the
training/state window before evaluation. This interval does not estimate
training-seed uncertainty.

## Frozen Gates

At development step 200, ordered must:

1. reduce macro EPE at least 5% versus VDA;
2. improve at least two of d3k3/d4k3/d5k1;
3. improve macro Bad2 and metric-depth MAE;
4. show the same macro-EPE direction at step 150.

For single-seed screening evidence of cached-context dependence, ordered must
beat position-matched no-history in training-only epipolar recall/margin and
development macro EPE. Removing history from the ordered-trained checkpoint at
inference must also erase at least half of the ordered-versus-VDA EPE gain.

After all selection outcomes and the manifest are frozen, open d6/d7 once.
Ordered must reduce equal-sequence macro EPE at least 5% versus VDA, improve EPE
on at least six of ten keyframes, and improve macro Bad2 and MAE. Otherwise no
500-step scale-up is allowed.

This is still a one-seed screen. Passing all gates authorizes matched multi-seed
and longer-run work; it does not by itself establish repeatability or a
doctoral-level contribution.

## Post-Pilot Scope

The phrase "statistical mediation" is removed. A later paper-level claim
requires multi-seed state-on/state-off effects and a preregistered paired
prediction: per-sequence improvement in epipolar margin predicts per-sequence
EPE reduction on branch-locked and external data. No learned projector, new
loss, or theory is added to rescue a failed pilot.
