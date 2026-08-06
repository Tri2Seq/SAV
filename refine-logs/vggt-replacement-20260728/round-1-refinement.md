# Round 1 Refinement: Full VGGT Frozen Separability Screen

## Claim and Scope

This is an engineering suitability screen, not the doctoral contribution. It
asks whether the unmodified full VGGT multi-frame latent contains materially
better rectified-stereo candidate evidence than released SAV/VDA and the same
VGGT called on singleton frames. A pass licenses one direct seed-0 transplant
pilot. A fail closes only this exact direct-transplant branch.

## Frozen Artifacts

- VGGT source commit:
  `a288dd0f14786c93483e45524328726ab7b1b4ce`.
- Checkpoint:
  `/home/ubuntu/zhixingyuan/develop/sjx/Graduate/external/weights/vggt/model.pt`,
  5,026,874,952 bytes; its SHA-256 is recorded by the prelaunch audit before
  inference.
- Feature tap: the 32-channel tensor entering
  `depth_head.scratch.output_conv2[2]`.
- Released SAV attachment: the frozen `depthnet.conv` 32-to-32, kernel-4,
  stride-4 convolution from `StereoAnyVideo_MIX.pth`.
- Sequences: `d1_k1`, `d2_k1`, `d5_k2`; first 20 frames; non-overlapping
  five-frame windows. No d8/d9 access.

## Unique Coordinate and Deployment Contract

The immutable VGGT path is:

`original RGB uint8`
`-> official PIL crop-mode preprocessing`
`-> [T,3,H_native,518] RGB [0,1]`
`-> frozen full VGGT`
`-> native 32-channel DPT latent`
`-> bilinear resize to [T,32,256,320], align_corners=False`
`-> released frozen SAV depthnet.conv`
`-> [T,32,64,80] canonical feature grid`.

VDA uses the released SAV path on its canonical 256x320 input and produces the
same 64x80 grid. Singleton VGGT repeats the identical contract one frame per
official model call. Left and right are separate calls in all VGGT branches;
there is no cross-view attention or state.

The prelaunch audit compares a torch tensor analog against the official PIL
tensor on the same uint8 image. The frozen tolerance is mean absolute error at
most `1/255` and maximum absolute error at most `3/255`. Failure prohibits
silently using the tensor analog; the screen continues only with the exact
official PIL path. The reported result records which path was used.

## Corrected Common Scorer

All three branches use exactly the same canonical 64x80 GT, mask, pixels, and
candidate set. GT disparity is resized to 64x80 and scaled by `80/320`.
Candidate offsets are input-image pixels
`{-4,-2,-1,0,1,2,4}`, likewise scaled by `80/320`.

For every common-valid pixel:

1. take the raw left feature and L2-normalize across channels with
   `epsilon=1e-6`;
2. bilinearly sample the raw right feature at each GT-centered candidate with
   `align_corners=True`, matching the archived coordinate convention;
3. L2-normalize each sampled vector with the same epsilon;
4. compute the channel dot product, now a strict cosine score.

The common-valid set is the intersection of the archived GT validity mask and
the in-bounds masks of every candidate. It is computed once from geometry and
reused unchanged for VDA, full VGGT, and singleton VGGT.

Metrics are:

- top-1: the zero-offset candidate is the unique maximum; exact score ties are
  split uniformly among tied maxima;
- top-2: the zero-offset candidate is within the two largest scores, with
  boundary ties receiving their fractional rank credit;
- pairwise: mean over the six negative candidates of
  `1[pos > neg] + 0.5 * 1[pos == neg]`;
- margin diagnostic: `pos - max(neg)`, never used as an absolute gate.

The script first recomputes released VDA with this scorer. It reports every
five-frame window and sequence-macro means; the three-sequence macro gives each
sequence equal weight.

## Prelaunch Audit

1. strict checkpoint load with zero missing or unexpected keys;
2. recorded hashes for source files, VGGT checkpoint, and SAV checkpoint;
3. hook registration changes official depth output by exactly zero;
4. hooked wrapper feature equals the direct official-call feature;
5. singleton output equals a repeated one-frame wrapper call;
6. outputs are finite, detached, shaped as contracted, and nondegenerate;
7. official PIL versus tensor-analog preprocessing errors are recorded against
   the frozen tolerance;
8. repeated right-only output equals right output after a left call;
9. one full five-frame window at official resolution fits one A100 40GB, with
   peak allocated memory and elapsed time recorded.

A wrapper implementation mismatch may be fixed and re-audited before viewing
screen metrics. An unresolved artifact/equivalence/state-leak/OOM failure closes
the screen; official resolution may not be reduced.

## Advancement Gate

The direct transplant advances only if `vggt_full`:

1. improves corrected macro top-1 over corrected VDA by at least 5 percentage
   points;
2. improves corrected six-negative pairwise accuracy over corrected VDA by at
   least 3 percentage points;
3. improves both metrics on at least two of the three sequences;
4. exceeds `vggt_singleton` on macro top-1 and pairwise accuracy.

Margin and top-2 remain diagnostics. No projector, tap sweep, resolution change,
feature-normalization sweep, joint-view call, or post-result rescue is allowed.
A pass licenses only the audited direct latent transplant and a four-card,
single-seed pilot with native VDA, optimizer-equivalent widened VDA, full VGGT,
and singleton VGGT. Training remains prohibited until all four gates pass.

