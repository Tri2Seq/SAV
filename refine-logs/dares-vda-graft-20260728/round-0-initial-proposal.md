# DARES-to-VDA Exact LoRA Graft

Date: 2026-07-28

## Status

Initial proposal for hostile review. No integration code, scoring run, or
training is authorized yet.

## Problem

Generic video-geometry latent replacements have not improved the endoscopic
stereo evidence used by StereoAnyVideo (SAV). StreamVGGT gave only a
low-single-digit corrected effect, while CUT3R and full VGGT failed their
frozen gates. FoundationStereo initialization also failed the direct
composition gate because its error structure was incompatible with SAV,
especially on d5.

The remaining backbone question is narrower: can a mature, endoscopy-adapted
update be transferred into SAV without changing the representation family,
feature channels, temporal head, or stereo interface?

## Audited compatibility fact

The released DARES depth checkpoint and SAV's Video Depth Anything Small
(VDA-S) branch use the same DINOv2-S spatial backbone. A read-only audit
compared all 12 attention blocks after loading the released SAV checkpoint:

- DARES base query vs. VDA fused-Q slice: maximum absolute difference 0.0.
- DARES base key vs. VDA fused-K slice: maximum absolute difference 0.0.
- DARES base value vs. VDA fused-V slice: maximum absolute difference 0.0.
- All corresponding attention biases are also identical.
- All 12 DARES query LoRA deltas and all 12 value LoRA deltas have nonzero
  Frobenius norm.

Thus DARES is not an unrelated feature transplant. Its learned update can be
merged exactly into the existing VDA attention weights:

\[
W_{q,l}' = W_{q,l} + B_{q,l} A_{q,l}, \qquad
W_{v,l}' = W_{v,l} + B_{v,l} A_{v,l},
\]

with \(W_{k,l}\), all other spatial weights, the VDA temporal DPT head, SAV's
32-channel attachment, convolutional stereo features, AAPC, context encoder,
and recurrent update blocks unchanged.

## Hypothesis

DARES learned a mature endoscopy-specific spatial attention update using its
released SCARED adaptation procedure. Because the source and target DINOv2-S
base weights are exactly identical, merging the low-rank updates preserves
the representation coordinates expected by VDA's temporal head. This should
be materially safer than replacing VDA with a foreign latent space.

The pilot tests only the engineering hypothesis:

> The official DARES spatial Q/V task vector, merged at its native layers,
> improves frozen SAV disparity accuracy while retaining SAV temporal
> stability.

No novelty, causal optics, generalization, or thesis claim is made from this
screen alone.

## Frozen branches

All branches load the same released SAV checkpoint and run the same released
inference path.

1. `sav_native`: no weight change.
2. `zero_graft`: execute the merge code with every LoRA delta multiplied by
   exactly zero. This must reproduce `sav_native` bitwise or within the
   predeclared deterministic tolerance.
3. `dares_graft`: merge each official DARES Q/V update into its corresponding
   VDA block.
4. `reverse_layer_control`: preserve every official update tensor and its
   Q/V role, but assign block \(l\)'s update to block \(11-l\). All tensors
   are 384-by-384 after multiplication, so this control has identical update
   count, ranks, norms, FLOPs, and parameter footprint.

No scalar multiplier, partial layer selection, Q-only/V-only selection,
normalization, projector, adapter, new head, output blend, or training is
allowed.

## Data and computation

- Development-only frozen screen: `d1_k1`, `d2_k1`, and `d5_k2`.
- First 20 frames per sequence, partitioned into four non-overlapping T=5
  windows.
- Canonical input resolution: 256 by 320.
- Released SAV inference: `iters=12`, FP32.
- The three sequence jobs may run independently on GPUs 0, 1, and 2.
- GPU 3 is reserved for the prelaunch audit.
- SCARED d8/d9 and any external confirmation cohort remain untouched.
- This is a deterministic frozen inference screen; there is no random seed.

## Ground truth and metrics

Use native uint16 disparity divided by 128. Resize with masked bilinear
interpolation to 256 by 320, multiply disparity by 320/native-width, and set
pixels with interpolated valid support at or below 0.999 to invalid.

The sole spatial-valid mask is resized GT disparity greater than zero. Any
nonfinite prediction on a GT-valid pixel fails the screen. Report per-window,
per-sequence, and equal-sequence macro:

- EPE;
- bad-1, bad-2, and bad-3 percentages;
- signed bias;
- median absolute error;
- disparity temporal change error (TCE), using only adjacent pairs within
  each T=5 window.

## Prelaunch gates

All must pass before scoring:

1. SAV and DARES checkpoint SHA-256 hashes are recorded.
2. SAV loads strictly.
3. DARES checkpoint contains the expected 12 Q/V base and LoRA tensor groups.
4. Every DARES base Q/K/V and attention bias is exactly equal to the
   corresponding loaded-SAV VDA tensor before merging.
5. The explicit merged tensor equals `base + B @ A` for every Q/V block.
6. K slices and all non-Q/V VDA tensors remain byte-identical after the
   correct graft.
7. `zero_graft` parameters are byte-identical to native parameters.
8. Native and zero-graft outputs have maximum absolute difference at most
   1e-6 on a T=5 window.
9. Reloading and grafting twice gives identical parameters and predictions.
10. All four branches produce finite, correctly shaped outputs.
11. One complete four-branch T=5 run fits on one A100 and reports peak memory
    and wall time.

Any failure blocks scoring.

## Advancement gates

All are required:

1. `dares_graft` macro EPE is at most 0.95 times `sav_native` macro EPE.
2. `dares_graft` macro bad-2 is strictly below native, and macro TCE is at
   most 1.02 times native.
3. `dares_graft` EPE is below native on at least two of three sequences.
4. `dares_graft` macro EPE is at most 0.97 times
   `reverse_layer_control` macro EPE.
5. `dares_graft` has lower EPE than `reverse_layer_control` on at least two
   of three sequences.

Failure closes the exact full-strength, all-layer, correctly ordered DARES
Q/V graft. It does not authorize multiplier, layer, Q/V, training, or
normalization rescue. Passing authorizes a separate claim-driven training
proposal, not training itself.

## Reviewer kill questions

1. Is reverse-layer assignment a sufficiently capacity- and norm-matched
   specificity control, or can it be unfair because layer semantics differ?
2. Does exact spatial-base equality justify composing DARES LoRA with the VDA
   temporal head, or is another compatibility sentinel required?
3. Are the 5% EPE, two-sequence, bad-2, TCE, and specificity gates strong
   enough to prevent a merely incidental frozen perturbation from advancing?
4. Is d1/d2/d5 an acceptable development-only screen given the immediately
   preceding Foundation pilot used the same clips?
5. What implementation or provenance error would invalidate the result and
   permit a single recomputation?
