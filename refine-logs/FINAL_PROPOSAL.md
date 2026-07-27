# Final Refined Proposal — Quad-PATH

## Status

**Proposal-ready, evidence-not-ready.** Independent final review: 8/10,
NOT READY. The algorithm is sufficiently specified for a decisive
implementation, but it is not yet a validated thesis contribution.

## Title

**Close the Loop Before Collapsing the Match: Selective Multi-Path Inference for
Endoscopic Stereo Video**

## Problem anchor

Estimate accurate, temporally stable metric depth from stereo endoscopic video.
Use SCARED datasets 1--7 for development and datasets 8--9 under the EndoDAV
test split; use DRENDS for secondary transfer. Beat released SAV and an
equal-supervision adapted SAV through a mechanism beyond fine-tuning,
ensembling, or output filtering.

## Dominant hypothesis

Endoscopic radiometry makes a correct per-frame stereo match locally ambiguous.
A correct adjacent-time candidate pair nevertheless induces a compatible
two-camera/two-time correspondence loop. Retaining several anchored candidates
and recursively marginalizing visible quadrilateral paths can recover the
correct mode; it is useful only if it beats equally learned one-step cycle and
aligned feature/cost propagation.

## Evidence before training

- Correct SCARED matches have 12.5% median and 58% p90 left/right relative
  brightness discrepancy; 97.3% of the variance is spatially varying.
- Anchored K=16 candidates attain recall@2 of 100.00%/94.58%/92.80% on
  d3k3/d4k3/d5k1 and preserve about 90% of the dense-range oracle EPE reduction
  on both hard clips.
- An oracle previous path makes quadrilateral ranking strong on hard clips:
  EPE 1.050/1.343 versus SAV 2.386/3.167 on d4k3/d5k1, but it harms the easy
  d3k3 clip.
- A non-oracle parameter-free filter is negative on all three clips. Therefore
  path reliability must be learned and selective; oracle headroom is not
  presented as a result.

## Development protocol, locked before learning

1. **PathEvidenceNet training:** EndoDAV training keyframes from SCARED datasets
   1--5.
2. **Architecture/model selection:** the already-used EndoDAV validation clips
   d3k3, d4k3, d5k1.
3. **Internal confirmation:** EndoDAV training keyframes from datasets 6--7 are
   excluded from PathEvidenceNet training and all threshold/model selection.
4. If and only if the mechanism passes, freeze all choices and retrain once on
   d1--7 with a predeclared step count. Then evaluate d8--9.
5. Keep d8k4/d9k4 and DRENDS Seq03--14 closed until the complete recipe is
   frozen.

The internal d6--7 cohort is confirmation for this new module, not globally
untouched data, because previous repository experiments have inspected it.

## State and geometry

At current left feature location `p`, retain K=16 disparities:

- `d_t^0(p)`: immutable frozen-SAV anchor;
- 15 distinct counterfactual peaks from frozen SAV correlation within ±12
  full-resolution pixels.

For local previous-left offset `r` in a fixed 3x3 support and previous candidate
`j`, define:

- previous left `p+r`;
- current left `p`;
- current right `q_t^k=p-(d_t^k,0)`;
- previous right
  `q_{t-1}^{j,r}=p+r-(d_{t-1}^j(p+r),0)`.

Candidate history `(j,k,r)` is supported when both left and right temporal
edges match in frozen-feature space. No raw-disparity or residual constancy is
assumed.

## One compact learned component

Freeze SAV completely. Train one shared **PathEvidenceNet**:

- one shared 1x1 projection of frozen left/right features to a 16-D descriptor;
- one shared 32-unit trunk;
- fixed outputs for candidate emission and null evidence.

All outputs share the projection and trunk and train under one joint posterior
decision loss. No separately tuned auxiliary loss or independent gating network
is allowed. Report total and per-output parameter counts.

## Visibility-aware K+1 recurrence

For each `(p,r,j)`, PathEvidenceNet produces logits over K valid current
candidates plus null. Out-of-bounds endpoints have negative-infinite candidate
logits. Normalizing K+1 logits gives `H_k` and `H_null`.

Let normalized `A_t(p,r)` be the learned-descriptor left correspondence
distribution and `alpha_{t-1}` the previous candidate posterior:

`C_t(k)=logsumexp_{r,j}[alpha_{t-1}(p+r,j)+A_t(p,r)+H_k(p,r,j)]`,

`N_t=logsumexp_{r,j}[alpha_{t-1}(p+r,j)+A_t(p,r)+H_null(p,r,j)]`.

Use a fixed birth prior `B(0)=0.9` and
`B(k>0)=0.1/(K-1)`:

`P_t(k)=logaddexp(C_t(k), N_t+log B(k))`,

`alpha_t(k)=logsoftmax_k(P_t(k)+L_theta(e_t^k))`.

At t=0 use B. Report null mass, null-to-anchor/alternative outcomes, posterior
entropy, and endpoint validity.

## Exact supervised decision target

Training GT is used only to create the training target. For candidate errors
`e_k=|d_k-d_GT|`, define improving alternatives

`I={k>0 : e_k + 0.5 px < e_0}`.

- If I is empty, the target is the anchor.
- Otherwise, target mass is distributed over I proportional to
  `exp(-e_k/0.5 px)`.

The sole objective is cross-entropy/KL from this target to the final posterior.
This treats unsupported banks as a decision problem over available candidates;
it never labels the anchor as geometrically correct merely because support is
poor. Report support@1/2 separately.

At inference, choose the best alternative only if its log posterior exceeds the
anchor by a single threshold selected on the model-selection cohort. Otherwise
return SAV. Report the full risk--coverage curve and the locked operating point.

## Matched controls

Independently train identical PathEvidenceNets with identical initialization,
data, objective, K, descriptors, null state, birth, and selection rule:

1. per-frame emissions;
2. single-map two-warp cycle using previous MAP and best left track;
3. one-step multi-cycle marginalizing all paths from the previous per-frame
   distribution but reinitializing every frame;
4. BiDA-style projected descriptor propagation without candidate-path state;
5. recursive Quad-PATH.

Also compare published SAV, adapted SAV fallback, BiDAStereo where protocol
support is feasible, and explicitly cite Lai et al. 2019 as the single-map
two-warp precursor.

## Compute

At 64x80, K=16, D=16, pairwise right-edge scoring is approximately 189 million
multiply-add terms per frame plus sampling/message operations. K=8,D=8 is about
24 million. Measure actual end-to-end latency and training peak memory at the
real clip resolution; chunking limits workspace but does not reduce arithmetic.

## Decisive gates

1. On internal d6--7 confirmation, the global threshold must keep easy-region
   EPE degradation below 0.5% relative and improve Bad2.
2. Recursive Quad-PATH must beat frozen SAV by at least 5% relative EPE and the
   strongest matched learned control by at least 3%.
3. It must capture at least 25% of the oracle reduction remaining after that
   control and lose most incremental gain after right-time shuffling.
4. The same mechanism interaction must be stronger under controlled,
   temporally smooth spatial right-view corruption and in natural
   high-discrepancy/valid-path strata.
5. Locked d8--9 and DRENDS results must preserve the improvement direction
   without motion-compensated temporal regression.

If any main gate fails, recursive path inference is rejected. A second
foundation model, motion network, SAV fine-tuning, or hyperparameter sweep may
not be added to rescue the mechanism.

## Scope of the mathematical inspiration

The transferable idea is to preserve several constrained path interpretations
until a closed evidence chain justifies collapse. The paper makes no claim that
poetry, wave kinetics, or Hilbert's sixth problem mathematically derives
Quad-PATH.
