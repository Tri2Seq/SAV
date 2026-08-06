# Hostile Senior Re-Review: Causal Geometry State as a Direct SAV Prior

## Summary

This is a substantial improvement. The heterogeneous tournament is gone, the
pilot is explicitly a screen, StreamVGGT is preregistered, d6/d7 are excluded
from training, and single-seed limitations are stated honestly. The feature
hook and 308x518 spatial contract are largely correct.

The central mechanism control is still not scientifically matched. In the
pinned StreamVGGT implementation, resetting the cache also changes later frames
from the learned "non-first-frame" camera/register tokens to the learned
"first-frame" tokens. The independent branch therefore changes both cached
history and current-frame tokenization. The shuffled branch is worse: inverse
permutation does not preserve the number or identity of predecessors for each
target frame, and it changes which target receives the first-frame tokens.
Moreover, `past_frame_idx` is unused and cached keys receive repeated 2D spatial
positions, so this model does not encode cache order as the proposal implies.

The proposal is close enough to refine rather than rethink. Integration smoke
work may begin, but the four training jobs should not launch until the state
controls, artifact pins, and firewall language are corrected.

## Assumptions

- Each branch trains a separate SAV core from the released checkpoint.
- The integration calls `aggregator` directly; `StreamVGGT.forward` does not
  pass its cache arguments through.
- Evaluation uses batch size one, as the incremental token slicing is unsafe
  for larger batches.
- d6/d7 and d8/d9 results already exist elsewhere in this project, even if they
  remain unseen by this branch before its recipe is frozen.
- "Average downsampler initialization" means initializing the existing
  trainable convolution, not replacing it with a permanently fixed operator.

## Scorecard

| Dimension | Score | Weight | Weighted |
|---|---:|---:|---:|
| Problem Fidelity | 9/10 | 15% | 1.35 |
| Method Specificity | 6/10 | 25% | 1.50 |
| Contribution Quality | 5/10 | 25% | 1.25 |
| Frontier Leverage | 8/10 | 15% | 1.20 |
| Feasibility | 6/10 | 10% | 0.60 |
| Validation Focus | 6/10 | 5% | 0.30 |
| Venue Readiness | 4/10 | 5% | 0.20 |
| **Overall** | **6.4/10** | **100%** | **6.40** |

## Principal Findings

1. **Independent is not a cache-only intervention.** The aggregator has
   separate learned camera/register tokens for the first frame and all later
   frames. Cache presence determines which token is used. Resetting the cache
   for every frame gives every frame the first-frame tokens. Any
   ordered-versus-independent difference therefore combines cached context with
   token-role effects.

2. **Shuffled is not target matched.** Under `[2,0,4,1,3]`, original frame 2 has
   zero predecessors instead of two, while original frame 3 has four
   predecessors, including frames that were future observations in the ordered
   run. Inverse-permuting outputs restores identities, not causal exposure,
   predecessor count, or token role.

3. **The implementation does not represent temporal order as claimed.**
   `past_frame_idx` is accepted and passed through but never used. Cached K/V
   tensors repeat the same 2D spatial RoPE positions for each cached frame.
   Permuting the same cached set would be effectively order invariant; the
   proposed shuffle acts by changing prefix membership, not by corrupting
   chronological order.

4. **The artifact pin contains concrete errors.** The official local and remote
   source HEAD is `05682bcb05683c4c71522e9cb618fc8ca349063c`; the proposed
   `05682bc3a3a71075a6ab571e4dcdddcf5d167f1b` does not resolve. The Hugging
   Face revision and 5,026,367,224-byte size are correct, but the immutable URL
   must use the revision rather than `main`; the LFS SHA-256 is
   `0ef9e440589da4f60445b463aec2174321ecc070cfe7939b14150e2bb0a5ed29`.
   The license is CC-BY-NC-SA-4.0, not CC-BY-NC-4.0.

5. **The feature contract is mostly sound.** Hooking the input to
   `output_conv2[2]` captures the pretrained 32-channel post-ReLU tensor. The
   192x320 to 308x518 geometry is correct. Torch bicubic interpolation is a
   documented tensor analogue, not pixel-identical to the official PIL
   transform; verify the discrepancy once rather than calling it exact official
   preprocessing.

6. **Checkpoint transplantation remains underspecified.** A strict SAV load
   cannot occur after replacing VDA with StreamVGGT. The procedure should
   strict-load released SAV first, replace only the frozen producer, and
   hash-check every retained SAV tensor. StreamVGGT must strict-load all
   safetensor keys, and the optimizer must be asserted to contain no StreamVGGT
   parameter.

7. **The firewall is branch-specific, not globally blind.** The 16-sequence
   d1-d5 split exists and correctly excludes d3k3/d4k3/d5k1; its SHA-256 is
   `07eb13d9858ea372037ad60e139f8724fb13dbcc691a43c0f1ba6126d7f0d057`.
   However, d6/d7 have been inspected in prior project branches and d8/d9 have
   already been evaluated in prior work. Call these branch-locked internal
   confirmation and previously used external evaluation, not unopened external
   tests.

8. **The confirmation gate is too permissive.** Any positive d6/d7 EPE
   direction, however tiny, permits scale-up. That does not independently
   confirm a "large" gain. Retain the 5% threshold, or predeclare a smaller but
   material threshold with per-dataset direction and uncertainty before viewing
   d6/d7.

9. **Single-seed language is now mostly honest.** The proposal correctly
   distinguishes screening, durability, and repeatability. The phrase "evidence
   for the mechanism" should still be "single-seed screening evidence,"
   especially because the controls are currently confounded.

10. **Separate training weakens causal attribution.** Ordered and state-off SAV
    cores can learn different compensations. Keep the separately trained
    controls, but also evaluate the ordered-trained checkpoint with state
    removed at inference. This costs no training and tests whether the winning
    system actually depends on cached state.

## Required Fixes

### Method Specificity: 6/10

**Weakness:** The main cache interventions alter special-token identity and
causal exposure, while the artifact pins and SAV transplant procedure contain
gaps.

**Concrete fix:** Add one minimal scientific wrapper that separates
`is_first_frame` from `cache_enabled`. For state-off, later targets must receive
the learned later-frame tokens while every global block receives no previous
K/V. Verify that the wrapper's ordered mode matches official incremental
inference at all five frames. Correct the source SHA, license, immutable
checkpoint URL/hash, batch-one assertion, and SAV
strict-load-then-replace procedure.

**Priority:** P0 before launching the four jobs.

### Contribution Quality: 5/10

**Weakness:** The current controls cannot support a cached-state mechanism, and
"corrupted history" misdescribes what the implementation does.

**Concrete fix:** Make ordered versus position-matched no-history the primary
mechanism contrast. Add ordered-trained/evaluation-state-off as a paired
inference intervention. Claim only that accumulated preceding-frame KV context
improves epipolar separability. Do not claim sensitivity to temporal order
unless the model is modified to encode and test temporal order explicitly.

**Priority:** P0.

### Feasibility: 6/10

**Weakness:** The integration has not established strict checkpoint
compatibility, official-wrapper equivalence, or actual 40GB behavior.

**Concrete fix:** Before training, require: all StreamVGGT keys loaded; all
retained SAV tensors equal the released checkpoint; hook installation changes
final depth by exactly zero; custom ordered inference matches official
inference within a frozen tolerance; batch size equals one; left/right caches
are distinct; and full SAV backward fits with recorded peak memory and step
time.

**Priority:** P0.

### Validation Focus: 6/10

**Weakness:** Firewall terminology overstates independence, the d6/d7
advancement threshold is non-material, and bootstrap aggregation is not fully
specified.

**Concrete fix:** Freeze a manifest containing split hash, source/checkpoint
hashes, branch definitions, metric code hash, and timestamp before development
evaluation. Rename d6/d7 "branch-locked internal confirmation." Predeclare
equal-sequence macro aggregation and a two-level sequence/contiguous-frame
bootstrap with block length fixed from training data. Require a material d6/d7
EPE gain, not merely a positive sign.

**Priority:** P0.

### Venue Readiness: 4/10

**Weakness:** Even a positive pilot remains a backbone-integration result, and
formal mediation is not defined.

**Concrete fix:** Replace "statistically mediates" with a predeclared paired
prediction claim unless a real mediation estimand is specified. Venue-level
advancement requires multi-seed state-on/state-off effects, branch-locked
confirmation, and evidence that per-sequence epipolar-margin changes predict
downstream EPE changes.

**Priority:** P1 after a positive pilot.

## Simplification Opportunities

- Delete the shuffled branch from the initial mechanism gate; it is not matched.
- Use GPU 3 for an official singleton control that quantifies the
  first-frame-token effect, while GPU 2 runs the position-matched no-history
  control.
- Defer wrong-history corruption until ordered state first beats the matched
  no-history branch.
- Do not run camera, point, or track heads; aggregator plus depth head is
  sufficient.
- Keep the post-pass convolution reinitialization conditional, but specify
  diagonal 4x4 weights of `1/16`, off-diagonal weights zero, bias zero, with the
  convolution remaining trainable.
- Remove formal mediation language from this pilot.

## Modernization Opportunities

- Resolve the checkpoint through the immutable Hugging Face revision and verify
  the LFS SHA-256 before loading.
- Keep the external checkout clean and record hashes of the three source files
  governing aggregator, attention, and DPT behavior.
- Implement cache/token separation in a thin local wrapper or minimal pinned
  patch, not a new feature module.
- Add a four-value equivalence test: official ordered, wrapper ordered,
  position-matched no-history, and official singleton.
- Do not add another modern backbone before this screen resolves.

## Drift Warning

**YELLOW.** There is no longer problem or backbone-family drift. The remaining
drift is mechanistic: the proposal describes chronological causal-history
corruption, while the pinned implementation exposes accumulated
predecessor-set context without using `past_frame_idx`. Narrow the thesis to
cached preceding-frame context unless code and controls genuinely isolate
temporal order.

## Verdict

**REFINE**

The revision has the correct research shape and is much closer to an executable
pilot. Correct the immutable pins, replace the confounded cache controls with a
position-matched no-history intervention, make the firewall language
branch-specific, and strengthen the d6/d7 gate. Smoke implementation may
proceed, but the four 200-step jobs are not yet scientifically authorized.
