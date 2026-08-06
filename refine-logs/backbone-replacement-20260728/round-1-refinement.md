# Refined Proposal: Causal Geometry State as a Direct SAV Prior

## Response to the Hostile Review

The first pilot is no longer a heterogeneous backbone tournament. CUT3R and
VGGT are removed from the training gate. StreamVGGT is the single preregistered
candidate, selected before any SCARED held evaluation because it provides:

1. an official causal KV-cache intervention;
2. an official pretrained 32-channel DPT activation;
3. exactly matched state-on and state-off controls without changing weights;
4. official BF16 inference support on A100.

This is a feasibility and mechanism screen, not final repeatability evidence.
No doctoral-level method claim is permitted merely because a backbone swap
wins.

## Problem Anchor and Falsifiable Thesis

**Accuracy goal.** Improve endoscopic stereo video disparity materially by
replacing SAV's frozen VDA-S monocular temporal prior with an already learned
causal 4D geometry state, while leaving stereo correlation, recurrence, loss,
and upsampling unchanged.

**Mechanism thesis.** StreamVGGT's cross-frame cached state improves the
epipolar separability of its official dense depth-head feature. If this is true,
ordered state must outperform the same weights and feature hook when cache is
reset per frame, and corrupting state history must weaken the gain.

**Honest interpretation boundary.**

- Full state beats VDA and both state controls: evidence for the mechanism.
- Full state beats VDA but not state controls: useful drop-in engineering gain,
  no temporal-state claim.
- State controls improve but full state does not: feature-basis effect, no
  causal-state claim.
- No StreamVGGT branch improves: reject this operational integration; because
  the released SAV adapter favors VDA, do not claim all 4D states are useless.

## Pinned External Artifacts

- StreamVGGT source:
  `https://github.com/wzzheng/StreamVGGT`, commit
  `05682bcb05683c4c71522e9cb618fc8ca349063c`.
- StreamVGGT checkpoint:
  `https://huggingface.co/lch01/StreamVGGT/resolve/main/model.safetensors`,
  repository revision `f9ba55b1955bc4f34337c51142158a9aa2862c7f`.
- Checkpoint byte size: `5,026,367,224`.
- Checkpoint SHA-256:
  `0ef9e440589da4f60445b463aec2174321ecc070cfe7939b14150e2bb0a5ed29`.
- Configuration: `img_size=518`, `patch_size=14`, `embed_dim=1024`.
- License boundary: the official repository is CC-BY-NC-4.0. This pilot is
  non-commercial research; any downstream release must preserve that boundary.

The local integration shall load no code from a moving remote revision.

## Exact Feature Contract

The replacement must return `[B,T,32,H/4,W/4]`, matching `DepthExtractor`.
There is no learned projector, fusion, gate, loss, or feature normalization.

1. SAV supplies ImageNet-normalized tensors. Recover RGB by
   `rgb = clamp(x * std + mean, 0, 1)`.
2. Apply the official crop-mode spatial rule to each `192x320` training crop:
   width `518`, aspect-preserving height rounded to a multiple of 14
   (`308x518`). Use bicubic interpolation, `align_corners=False`, antialiasing
   enabled. There is no padding or valid-mask ambiguity at this aspect ratio.
3. Run the official `StreamVGGT.aggregator` incrementally with one frame per
   call and the official KV-cache. The cache is a local variable, initialized
   to `[None] * aggregator.depth` for every five-frame sample. Left and right
   clips are separate calls and can never share cache.
4. Run the official `depth_head` only. Capture the input of
   `depth_head.scratch.output_conv2[2]`, i.e. the 32-channel activation after
   the pretrained `128 -> 32` convolution and ReLU and before the final
   `32 -> 2` prediction convolution.
5. Aggregator execution uses official A100 BF16 autocast; the official DPT head
   controls its own precision. The captured tensor is detached. No gradient or
   optimizer state exists for StreamVGGT.
6. Reshape the hook tensor to `[B,T,32,308,518]`, resize to `[H,W]` with
   bilinear interpolation and `align_corners=False`, then apply SAV's existing
   trained `Conv2d(32,32,kernel_size=4,stride=4)`.
7. At construction, verify that every StreamVGGT parameter loaded and that the
   final depth prediction produced by the hooked forward is unchanged by
   installing/removing the hook.

## Native State Interventions

All three StreamVGGT branches use the same checkpoint, preprocessing, hook,
precision, SAV initialization, data order, optimizer, and loss.

- **ordered:** process original frame order with one cache reset per sample.
- **independent:** initialize a fresh cache and `past_frame_idx=0` for every
  frame. This is the native state-disabled control.
- **shuffled:** fixed permutation `[2,0,4,1,3]`; update the cache in that order,
  then inverse-permute features to their original frame identities. Every
  output retains its own current image, weights, and hook, but receives a
  corrupted causal history. The permutation is fixed before evaluation and is
  not sampled.

For all modes, state resets between samples and stereo views. No cache survives
a `DepthExtractor.forward` call.

## Fairness Boundary

The released SAV `depthnet.conv` is initialized for VDA-S. Keeping it answers
the operational question the user cares about: can a mature module be directly
substituted and still deliver a large gain? A positive StreamVGGT result is
conservative. A negative result is not representation-level evidence.

If and only if the operational pilot passes, a second matched test will replace
the stride-4 convolution initialization in VDA and StreamVGGT with the same
deterministic per-channel 4x4 average downsampler, then train both. This later
test removes VDA-basis privilege; it is not allowed to rescue selection in the
first pilot.

## Data Firewall

Use one seed (`0`) for this screening stage.

- **Training:** the frozen file
  `splits/scared_video/backbone_pilot_train_d1_d5.txt`, containing 16 sequences
  from datasets 1--5. It preserves the official EndoDAV exclusions.
- **Development selection:** `d3k3`, `d4k3`, `d5k1`; never used for gradients.
- **Internal confirmation:** every d6/d7 sequence, entirely absent from pilot
  training and selection. Do not evaluate these until the four 200-step jobs
  and the selection rule are frozen.
- **External locked tests:** d8/d9 and unused DRENDS remain unopened.

This supersedes the original d1--7 training statement for this experiment.

## Four-GPU Pilot

Every job starts from `checkpoints/StereoAnyVideo_MIX.pth` and uses 200 updates,
seed 0, identical shuffled training order, `sample_len=5`, crop `192x320`,
batch 1, six SAV update iterations, LR `3e-5`, weight decay `1e-5`, and the
existing full-core loss:

| GPU | Branch | Scientific role |
|---:|---|---|
| 0 | VDA-S | matched released-backbone baseline |
| 1 | StreamVGGT ordered | primary accuracy and state-on branch |
| 2 | StreamVGGT independent | same-model state-off control |
| 3 | StreamVGGT shuffled | same-model corrupted-history control |

Checkpoints are saved at 50, 100, 150, and 200 updates. Candidate features are
computed left/right sequentially under `no_grad`; only the existing SAV modules
backpropagate. The smoke test records peak allocated GPU memory, step time,
finite loss, feature variance, and exact output shape before four jobs launch.

## Pretraining-Only Diagnostic

Before held evaluation, run on training sequences only:

- finite fraction and per-channel/spatial standard deviation;
- GT-centered candidate recall@1 and recall@2 over the same fixed disparity
  offsets for VDA, ordered, independent, and shuffled features;
- positive-versus-hard-negative margin with paired frame/block summaries.

This diagnostic can reject a degenerate hook. It cannot select thresholds or
modify the interface. The mechanism receives preliminary support only if
ordered improves candidate recall or margin over both state controls.

## Frozen Selection Gate

EPE is primary. At step 200, ordered StreamVGGT must:

1. reduce macro EPE by at least 5% versus matched VDA;
2. improve EPE on at least two of the three development clips;
3. improve macro Bad2 and metric-depth MAE directionally;
4. have the same macro-EPE direction at step 150;
5. beat both StreamVGGT state controls in macro EPE for a mechanism claim.

Report AbsRel and DTCE without using them for selection. Use a paired
contiguous-frame-block bootstrap for evaluation uncertainty, explicitly
labelled as evaluation sampling uncertainty rather than seed uncertainty.

If ordered passes criteria 1--4 but not 5, advance only the engineering result.
If it fails criteria 1--4, stop this branch and do not add a learned adapter or
theory.

## Independent Confirmation and Scale-Up

Only after freezing the selection outcome, evaluate all four step-200
checkpoints once on d6/d7. A passing candidate must retain positive macro EPE,
Bad2, and MAE directions there; the 5% threshold remains desirable but is not
required at this short-screen stage.

Only an ordered branch that passes development and d6/d7 may receive a matched
500-update run. A 500-update result is a durability check, not seed
repeatability. Multi-seed experiments and external locked evaluation remain
mandatory before a thesis/paper claim.

## Complexity and Claim Budget

- New trainable parameters: zero.
- New losses: zero.
- Candidate-specific tuning: zero.
- Primary novelty at this stage: none claimed.
- Potential doctoral contribution: only after the same-model state intervention
  produces a large, independently confirmed gain and training-only epipolar
  separability statistically mediates the downstream improvement. The theory
  must then explain that measured mechanism, not decorate the backbone swap.
