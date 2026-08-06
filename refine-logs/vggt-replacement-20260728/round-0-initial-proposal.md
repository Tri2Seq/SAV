# Research Proposal: Full VGGT Frozen Separability Screen

## Problem Anchor

- Bottom-line problem: obtain a large, defensible endoscopic stereo accuracy
  improvement, with mature module reuse preferred over speculative redesign.
- Must-solve bottleneck: a replacement video encoder must supply better stereo
  candidate evidence, not merely stronger generic geometry semantics.
- Non-goals: claim that a backbone swap is doctoral innovation, rescue failed
  StreamVGGT/CUT3R branches, or train a third transplant without a cheap signal.
- Constraints: single seed only if training is later authorized; four GPUs;
  d8/d9 untouched; official VGGT source/checkpoint frozen.
- Success condition: official full-window VGGT DPT latent must materially beat
  VDA and official singleton VGGT on training-only GT-centered epipolar
  separability before any SAV integration.

## Motivation and Claim Limit

StreamVGGT and CUT3R direct transplants failed. Full offline VGGT remains
mechanistically different from StreamVGGT: it alternates 24 frame-attention and
24 global-attention blocks over the complete five-frame window rather than
incrementally caching only past global context. This may produce a stronger
window-consistent geometric latent.

The screen tests only engineering suitability. Passing does not establish
endoscope specificity or a paper contribution; it only licenses a strict
transplant pilot whose later method must add an endoscope-specific mechanism.

## Immutable Artifacts

- Source: `/external/vggt`, commit
  `a288dd0f14786c93483e45524328726ab7b1b4ce`.
- Checkpoint: `/external/weights/vggt/model.pt`, 5,026,874,952 bytes.
- Aggregator hash:
  `c994d7231eda2380f208355a64bce3cd7c4b97ef06393355e632415bfc1513e5`.
- DPT hash:
  `b83ff030043f2ba808afb0c0ebc2f40f1d2ddc9d0b4b847bdfd53670f2d03e17`.
- Feature: the exact 32-channel tensor entering
  `depth_head.scratch.output_conv2[2]`.
- Preprocessing: official crop-mode geometry, width 518, aspect-preserving
  bicubic resize, height rounded to a multiple of 14, RGB `[0,1]`.

## Branches

- `vda`: released SAV VDA depth latent, already measured.
- `vggt_full`: official VGGT on non-overlapping five-frame windows.
- `vggt_singleton`: official one-frame call for every frame.

Left and right views are called separately. No tokens or state cross views.
All VGGT parameters are frozen and no attachment layer is used in this screen.

## Prelaunch Audit

1. strict checkpoint load with no missing/unexpected keys;
2. hook changes official depth output by exactly zero;
3. wrapper hooked features match a direct official forward call;
4. first frame of a one-frame full call equals singleton exactly;
5. output is finite, detached, `[T,32,H,W]`, and nondegenerate;
6. torch tensor preprocessing is compared to official PIL preprocessing on the
   same uint8 image;
7. one five-frame window fits one A100 40GB, recording peak memory and time;
8. left-then-right output equals fresh right-only output, proving no state leak.

Any audit failure closes the screen without source patches or lower resolution.

## Frozen Evidence Protocol

Use only `d1_k1`, `d2_k1`, `d5_k2`, first 20 frames, non-overlapping `T=5`
windows, input 256 pixels high. Use the same GT valid mask and candidate offsets
`{-4,-2,-1,0,1,2,4}` as the archived StreamVGGT probe.

For each latent:

1. interpolate GT disparity to the feature grid;
2. sample right features at GT-centered horizontal offsets;
3. report correct-candidate top-1, top-2 recall, correct-vs-hard-negative
   pairwise accuracy, and margin;
4. macro-average by sequence.

No learned projector, feature normalization sweep, tap sweep, or joint-view
VGGT call is permitted after results.

## Advancement Gate

Authorize strict SAV integration only if `vggt_full`:

1. improves macro top-1 over VDA by at least 5 percentage points;
2. improves macro pairwise accuracy over VDA by at least 3 points;
3. improves both metrics on at least two of three sequences;
4. beats `vggt_singleton` on macro top-1 and pairwise accuracy;
5. has positive correct-vs-hard-negative macro margin direction.

Failure closes full VGGT replacement without SAV training. Passing authorizes
only the already-audited direct DPT-latent transplant and a four-card seed-0
pilot against native VDA, an optimizer-equivalent widened control, and
singleton VGGT. It does not authorize d8/d9 or a paper claim.
