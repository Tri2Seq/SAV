# Round 0 Proposal: Video Multi-Hypothesis Coarse Search

## One Hypothesis

SAV's 1/16 stage begins from zero disparity and follows one locally observed
AAPC trajectory. In endoscopic macro geometry, repeated tissue texture,
specularity, and large disparity can place the correct correspondence in a
different scanline mode. Once initialized in the correct mode, SAV's pretrained
local video updater is already capable of refinement.

Therefore:

> Keeping several global scanline modes only at 1/16 resolution, refining them
> with the existing video updater, and collapsing them before 1/8 refinement
> will improve disparity more than equal-budget continuation of the original
> single trajectory.

## Mature Module Being Reused

The multi-peak and cascade-search principle is taken from MC-Stereo (3DV 2024).
IGEV++ and cascade stereo provide related multi-range geometry-volume evidence.
This component is prior art and is not the novelty claim.

## Minimal SAV Integration

For normalized coarse features
\(f^L,f^R\in\mathbb R^{BT\times C\times H/16\times W/16}\), form the valid
rectified scanline score

\[
S_t(p,d)=\langle \hat f^L_t(p),\hat f^R_t(p-(d,0))\rangle,
\quad 0\le d\le x_p.
\]

Take the top \(K=3\) separated peaks and append SAV's original zero-disparity
initialization as a fallback. Each hypothesis reuses the same AAPC,
`corr_mlp`, 3D update block, and number of coarse iterations. Parameters are
shared across hypotheses. At the end of 1/16 refinement, score each hypothesis
by its refined normalized feature agreement and retain one hypothesis per
pixel. The original 1/8 and 1/4 stages then run unchanged.

The first implementation may use hard selection with stopped gradients because
the initial experiment is a frozen mechanism diagnostic. A learned selector,
new confidence network, teacher, new backbone, or output refiner is prohibited
at this gate.

## Pilot Order

1. **Frozen top-1 gate on d1--7:** replace only zero initialization with the
   strongest valid global peak. Report macro EPE and large-disparity/edge
   strata against frozen promoted SAV.
2. **Frozen top-3 gate on d1--7:** add the zero fallback and three shared
   trajectories. It must beat both zero initialization and global top-1.
3. **Matched training:** only after Gate 2, train on d1--7 from the same
   promoted checkpoint and budget as continued full-core adaptation.
4. **Locked d8/d9 evaluation:** evaluate once after all choices are frozen.

The source-only RRESM wavelet refiner is evaluated separately as a published
accuracy control. It cannot establish this matching mechanism.

## Failure Gates

- Stop if frozen top-1 does not improve at least two of EPE, Bad1, and Bad2 on
  the d1--7 aggregate or if it materially regresses more than half the clips.
- Stop if top-3 does not beat top-1 by at least 2% relative EPE on the
  high-error half of clips.
- Stop if matched training does not beat ordinary continuation by at least 3%
  relative EPE while improving Bad2.
- Do not tune or select anything from d8/d9.

## Possible Doctoral Extension, Not Yet Claimed

If multi-peak search passes, the original question becomes how an unordered
set of stereo modes should survive across an endoscopic video when visibility
changes. A later method may treat disparity as a set-valued field until
temporal evidence eliminates modes, rather than collapsing every frame
independently. That extension requires a separate novelty review and causal
ablation. It is not authorized by a positive multi-peak pilot alone.

## Complexity

The frozen diagnostic adds no trainable component and changes only the 1/16
stage. Its worst-case coarse compute is four trajectories, while all expensive
VDA feature extraction and finer refinement remain shared.
