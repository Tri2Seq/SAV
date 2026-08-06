# Round 2 Refinement: Full VGGT Frozen Separability Screen

## Claim and Scope

This is an engineering suitability screen, not the doctoral contribution. It
asks whether the unmodified full VGGT multi-frame latent contains materially
better rectified-stereo candidate evidence than released SAV/VDA and the same
VGGT called on singleton frames. A pass licenses a separate review of one
direct seed-0 transplant pilot. A fail closes only this exact fixed-checkpoint,
official-preprocess, current-tap, separate-view, no-projector branch.

## Frozen Artifacts and Data

- VGGT source commit:
  `a288dd0f14786c93483e45524328726ab7b1b4ce`.
- VGGT checkpoint:
  `/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/weights/vggt/model.pt`,
  5,026,874,952 bytes, SHA-256
  `d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0`.
- SAV checkpoint: `checkpoints/StereoAnyVideo_MIX.pth`, SHA-256
  `04a56e5ccc9694429ae1c5f26ff3e926c8e4fb475d06efeb36a10d651422da6a`.
- Feature tap: the 32-channel input to
  `depth_head.scratch.output_conv2[2]`.
- Attachment: released frozen SAV `depthnet.conv`, 32-to-32, kernel 4,
  stride 4.
- Data: `d1_k1`, `d2_k1`, `d5_k2`; first 20 frames; non-overlapping T=5
  windows. No d8/d9 access.

## One Scored Deployment Path

Every scored VGGT frame follows exactly:

`original RGB uint8`
`-> official load_and_preprocess_images(..., mode="crop")`
`-> [T,3,H_native,518] float32 RGB [0,1]`
`-> frozen official VGGT`
`-> native 32-channel DPT latent`
`-> cast float32`
`-> bilinear resize to [T,32,256,320], align_corners=False`
`-> released frozen SAV depthnet.conv in float32`
`-> [T,32,64,80] canonical feature`.

No tensor approximation can supply scored input. The PIL-versus-tensor
comparison is a diagnostic only and cannot select or change the scored path.
Its frozen reporting thresholds are mean absolute error `1/255` and maximum
absolute error `3/255`; exceeding them is reported but does not alter official
PIL inference.

VDA follows released SAV preprocessing at 256x320 and ends at the identical
64x80 grid. Full VGGT uses each five-frame window in one call. Singleton VGGT
uses exactly one official call per frame. Left and right use separate calls.

## Numerical Execution Contract

- Hardware: NVIDIA A100 40GB.
- All models call `eval()` and `requires_grad_(False)`.
- All extraction occurs under `torch.inference_mode()`.
- VGGT weights remain float32; input is float32. Following the official A100
  inference path, only the official VGGT forward is enclosed by CUDA autocast
  with `dtype=torch.bfloat16`.
- The hooked latent is cast to float32 before canonical resize. Attachment,
  VDA extraction, geometry, strict-cosine scoring, and metric accumulation are
  float32 with autocast disabled.
- `torch.backends.cuda.matmul.allow_tf32` and
  `torch.backends.cudnn.allow_tf32` are recorded. They are set to `True` before
  any inference and remain unchanged across branches.

Before any metric is computed or printed, the run writes a frozen manifest
containing the complete CLI/config, CUDA/PyTorch/device versions, all artifact
hashes above, source-file hashes, probe-script SHA-256, numerical contract, and
data path/frame list. Metric output is written separately only after prelaunch
passes.

## Unique Geometry and Scorer

The canonical input GT is `d256` in 256x320 input pixels and `valid256`.
The only feature-grid transforms are:

`d64 = bilinear(d256[:,None], size=(64,80), align_corners=False)[:,0] * 80/320`

`valid64 = nearest(valid256[:,None].float(), size=(64,80))[:,0] > 0.5`.

For feature-grid pixel `(x_l,y)` and input-pixel offset
`o in {-4,-2,-1,0,1,2,4}`:

`x_r(o) = x_l - d64 - o * 80/320`, `y_r = y`.

The common-valid mask is fixed once from geometry:

`valid64 AND all_o(0 <= x_r(o) <= 79)`.

It is reused bit-identically for VDA, full VGGT, and singleton VGGT. Right
features are sampled bilinearly with zero padding and `align_corners=True`.
The raw left vector and each raw sampled right vector are then separately
L2-normalized across 32 channels with epsilon `1e-6`; their dot product is the
strict cosine score.

For the zero-offset positive score:

- top-1 gives expected tie credit `1 / number_of_tied_maxima` if the positive
  is tied for the maximum, otherwise zero;
- top-2 gives expected inclusion credit under uniform ordering of exact ties:
  zero if at least two scores are strictly greater, otherwise
  `min(1, (2 - number_strictly_greater) / number_equal)`;
- pairwise is the mean over six negatives of
  `1[pos > neg] + 0.5 * 1[pos == neg]`;
- margin is `pos - max(neg)` and is diagnostic only.

The scorer reports every T=5 window, sequence means over its four windows, and
the equal-weight mean over three sequences. Corrected VDA is recomputed, never
copied from the archived flawed scorer.

## Prelaunch Audit

Before opening metric output:

1. strict VGGT and SAV loads have zero missing/unexpected keys;
2. all artifact, source, config, frame-list, and script hashes are recorded;
3. the hook changes official depth output by exactly zero;
4. wrapper hook output equals direct official-call hook output;
5. repeated singleton wrapper calls are exactly reproducible;
6. features are finite, detached, contracted in shape, and nondegenerate;
7. official PIL versus tensor-analog diagnostic errors are recorded;
8. right-only output is exactly unchanged by a preceding left call;
9. one official T=5 call fits one A100 40GB; peak allocated bytes and wall time
   are recorded.

A wrapper implementation mismatch may be corrected and the audit restarted
only before metric output is opened. Unresolved artifact/equivalence/state-leak
or OOM failure closes the screen. Resolution cannot be reduced.

## Advancement Gate

Full VGGT advances only if all conditions hold:

1. corrected macro top-1 minus corrected VDA macro top-1 is at least 5.0
   percentage points;
2. corrected macro six-negative pairwise minus corrected VDA macro pairwise is
   at least 3.0 percentage points;
3. on at least two of three sequences, both its top-1 delta and its pairwise
   delta over corrected VDA are strictly greater than zero;
4. its macro top-1 and pairwise are each strictly greater than singleton VGGT.

No projector, tap sweep, resolution change, normalization sweep, joint-view
call, or post-result rescue is allowed. A pass still does not authorize SAV
training; it requires separate review. A fail prohibits training this direct
branch.

