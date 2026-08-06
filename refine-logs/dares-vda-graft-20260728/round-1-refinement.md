# DARES-to-VDA Exact LoRA Graft: Round 1 Refinement

Date: 2026-07-28

## Claim boundary

This remains a frozen compatibility and specificity screen. Even if it
passes, it does not establish generalization, scientific novelty, or a
trainable method. It can authorize only a separate claim-driven training
proposal.

## Split audit and frozen cohorts

The original d1k1/d2k1/d5k2 cohort is removed. A read-only audit of DARES
official `splits/endovis` shows:

- train: 15,351 rows across 22 folders;
- validation: 1,705 rows across six folders;
- test: 551 rows across seven folders;
- validation-folder intersection with train: zero;
- test-folder intersection with train: zero.

The original d1k1/d2k1/d5k2 first-frame ranges substantially overlap DARES
train and are therefore forbidden for the primary screen.

The frozen pilot is the complete six-folder DARES validation cohort:

1. `d2_k3`
2. `d3_k3`
3. `d4_k3`
4. `d5_k3`
5. `d6_k3`
6. `d7_k3`

Use the first 20 processed frames of every folder, split into four
non-overlapping T=5 windows. The folders are train-disjoint but were available
for DARES model selection, so a positive pilot is still validation evidence,
not external generalization.

Only a passing pilot can authorize a separately frozen confirmation on all
seven DARES official test folders. The confirmation is not part of this
round. SCARED d8/d9 remains sealed.

## Exact graft

All 175 mapped DINOv2-S spatial-backbone tensors are elementwise identical
between the DARES checkpoint base and the VDA-S base loaded by released SAV.
The global maximum absolute difference is 0.0.

For block \(l\), split VDA fused QKV weights in the native contiguous order
`[Q,K,V]`, verified against the checkpoint:

\[
W'_{q,l}=W_{q,l}+B_{q,l}A_{q,l},\quad
W'_{k,l}=W_{k,l},\quad
W'_{v,l}=W_{v,l}+B_{v,l}A_{v,l}.
\]

Biases are unchanged because the official DARES LoRA linears are bias-free.
No LoRA alpha or rank normalization exists in the official wrapper.

The merge function accepts only a pristine loaded-SAV model and records an
immutable graft marker. Calling it twice on one instance raises an error.

## Frozen branches

1. `sav_native`: released SAV without mutation.
2. `zero_graft`: execute the exact merge path with each delta multiplied by
   zero.
3. `dares_graft`: assign every official Q/V delta to its native block.
4. `group_cycle_control`: assign source blocks to target blocks by the fixed
   map `[1,2,0,4,5,3,7,8,6,10,11,9]`, preserving all four three-layer groups
   and the neighborhood of VDA taps `[2,5,8,11]`.

Every post-multiplication delta is 384 by 384. Correct and cycle branches have
the same 24 matrices, ranks, Frobenius norms, total parameter displacement,
FLOPs, and parameter count. The control breaks learned layer identity without
moving updates across coarse depth groups. Full reverse assignment may be
reported only as a non-gating diagnostic and is omitted from the primary run.

No multiplier, partial layer subset, Q-only/V-only branch, normalization,
projector, adapter, output blend, training, or post-result rescue is allowed.

## Prelaunch audit

All checks are mandatory:

1. Record SHA-256 for SAV, VDA-S, and DARES checkpoints; both repository
   commits; dirty-worktree status; CUDA, driver, PyTorch, Python, and GPU.
2. Save the complete 175-tensor key mapping. Record source/target key, shape,
   dtype, and content hash. Require global maximum difference 0.0.
3. For all 24 A/B tensors, record key, shape, rank, dtype, hash, `B@A`
   Frobenius norm, and maximum absolute value. Require finite, nonzero deltas.
4. Assert the VDA fused-QKV first dimension is exactly three contiguous
   384-channel slices. Compare each slice with DARES Q/K/V base weights and
   biases exactly.
5. On a fixed deterministic FP32 token tensor, compare the original DARES
   wrapped query/value result `W(x)+B(A(x))` against a single fused
   `Linear(W+B@A)` result. Maximum absolute error must be at most `2e-6`.
6. Verify the explicit correct and cycle merged tensors against their formula
   for every block.
7. Hash every SAV parameter and persistent buffer before and after graft.
   Only the 12 fused QKV weight tensors may change. Their K slices and biases
   must remain byte-identical. Every other parameter and buffer must be
   byte-identical.
8. `zero_graft` parameters and buffers must be byte-identical to native.
9. Native and zero-graft predictions on a T=5 window must have maximum
   absolute difference at most `1e-6`.
10. Starting from two independently loaded pristine models and applying the
    same graft must produce identical parameters, buffers, and predictions.
    A second graft call on one model must raise an error.
11. Capture the four VDA spatial taps `[2,5,8,11]` and VDA temporal-head
    output for native, correct, and cycle branches. Record shape, dtype,
    finiteness, and RMS; shapes and dtypes must match native and all values
    must be finite. RMS is diagnostic, not a tuning signal.
12. All four branches must return finite released-convention disparities of
    shape `[5,1,256,320]`.
13. One full four-branch T=5 execution must fit on one A100. Record peak
    memory and per-branch wall time.

Prelaunch creates one immutable protocol manifest containing source hashes,
cohort frame and GT hashes, branch map, metric definitions, and gates. Score
must verify the exact audit-manifest hash before inference. Aggregate must
verify every score file's parent audit hash, protocol hash, source hashes,
branch map, frame list, and source-code hash before reading metrics.

## Metrics

Use the same released SAV FP32 inference and masked-GT protocol as the closed
Foundation screen:

- input 256 by 320;
- `iters=12`;
- native uint16 disparity divided by 128;
- masked bilinear resize and `320/native_width` disparity scaling;
- support at or below 0.999 invalid;
- sole spatial mask `GT>0`;
- any nonfinite valid prediction fails;
- EPE, bad-1/2/3, bias, median absolute error;
- TCE only for adjacent frames within each T=5 window;
- equal-window sequence means and equal-sequence macro means.

## Pilot advancement gates

All are required:

1. Correct-graft macro EPE is at most `0.95 * native`.
2. Correct-graft macro bad-2 is strictly below native, and macro TCE is at
   most `1.02 * native`.
3. At least four of six sequences have correct-graft EPE at most
   `0.98 * native`.
4. Every sequence has correct-graft TCE at most `1.05 * native`.
5. Correct-graft macro EPE is at most `0.97 * group-cycle-control`.
6. At least four of six sequences have correct-graft EPE at most
   `0.98 * group-cycle-control`.

Failure closes the exact full-strength, all-layer, correctly ordered DARES Q/V
graft. Passing authorizes a separate protocol for the complete official DARES
test-folder confirmation. It does not authorize training.

## Permitted recomputation

One recomputation is allowed only for a demonstrated implementation or
provenance violation that existed before results and invalidates a mandatory
sentinel. A failed effect-size, direction, or specificity gate cannot be
recomputed or rescued.
