# Round 4 — Refined Proposal

## Title and anchor

**Close the Loop Before Collapsing the Match: Selective Multi-Path Inference for
Endoscopic Stereo Video**

The immutable benchmark/task anchor is unchanged: SCARED d1--7 development,
d8--9 EndoDAV test, DRENDS secondary, and a mechanism beyond SAV fine-tuning,
ensembling, or output smoothing.

## Honest status

The first non-oracle parameter-free Quad-PATH filter used K=8, fixed 8-D random
projections, frozen stereo emissions, full previous candidate probability, and
the quadrilateral recurrence. It failed:

| clip | anchor EPE | best nonzero-coverage pilot EPE | alternative coverage |
|---|---:|---:|---:|
| d3k3 | 0.272 | 0.282 | 0.19% |
| d4k3 | 2.530 | 2.577 | 0.97% |
| d5k1 | 3.272 | 3.299 | 0.65% |

Less conservative thresholds are substantially worse; more conservative ones
select no alternatives and equal SAV. Thus frozen random descriptors cannot
bootstrap the oracle path. This negative gate is retained, not hidden.

The remaining testable hypothesis is narrower: a small scorer trained on d1--7
can recognize reliable stereo-temporal loop evidence while the identical
scorer without recursive multi-path state cannot.

## One trainable component

SAV remains completely frozen. A single shared **PathEvidenceNet** contains:

1. a 1x1 projection of frozen left/right SAV features to a 16-D normalized path
   descriptor;
2. a two-layer per-candidate emission head using stereo correlation, peak
   shape, anchor flag/offset, endpoint validity, and descriptor residual;
3. one null-evidence logit from right-edge maximum similarity and margin.

These are heads of one compact module, trained jointly. It cannot propose
disparity or motion. Report its exact parameter count; a parameter-matched
per-frame head is mandatory.

## Candidates and quadrilateral state

Candidate zero is the immutable SAV disparity. Fifteen feature-ranked
counterfactuals from ±12 px form K=16. Current candidate k and previous
candidate j, together with fixed left displacement r in a 3x3 neighborhood,
induce current/previous right endpoints. PathEvidenceNet scores the left
temporal edge and candidate-specific right temporal edge.

## Visibility-aware normalized recurrence

For each `(p,r,j)`, form logits over K current candidates plus one null state:

- valid candidate logit: projected right-edge cosine divided by temperature;
- out-of-bounds endpoint: negative infinity;
- null logit: PathEvidenceNet's uninformative-edge score.

Normalize over K+1. Let `H_k` be candidate log-probabilities and `H_null` the
null log-probability. With normalized previous `alpha` and normalized left
correspondence `A`, compute

`C_t(k)=logsumexp_{r,j}[alpha_{t-1}(p+r,j)+A_t(p,r)+H_k(p,r,j)]`,

`N_t=logsumexp_{r,j}[alpha_{t-1}(p+r,j)+A_t(p,r)+H_null(p,r,j)]`.

Since candidate and null mass jointly sum to one, the predictive prior is

`P_t(k)=logaddexp(C_t(k), N_t+log B(k))`,

where B is an anchor-heavy birth prior. This is normalized, sends invalid or
uninformative paths back to safe birth, and removes an arbitrary reset scalar.
The posterior is

`alpha_t(k)=logsoftmax_k(P_t(k)+L_theta(e_t^k))`.

At t=0 use B. Unsupported-GT pixels receive no selection loss. Output is MAP,
but an alternative must also exceed the anchor by one globally frozen log-odds
threshold. Report risk--coverage curves, null/fallback rates, and conditional
errors.

## Strong matched controls

All controls use identical candidates, PathEvidenceNet, visibility/null state,
birth prior, output rule, parameter count, and descriptor compute:

1. **Per-frame:** current emissions only.
2. **Single-map cycle:** previous SAV/MAP candidate and best left
   correspondence; this corresponds to a single depth/flow two-warp cycle.
3. **One-step multi-cycle:** marginalize all `(r,j)` using the previous
   *per-frame* candidate distribution, but reinitialize it each frame. This has
   identical K² right-edge compute and uncertain paths, but no recursive history.
4. **Recursive Quad-PATH:** use the transported posterior `alpha_{t-1}`.
5. **BiDA-style descriptor propagation:** use the same left correspondence to
   aggregate projected right descriptors, then rescore current candidates,
   without an explicit candidate-path posterior.

This isolates whether bounded recursive candidate identity—not cycle evidence
or compute alone—causes the gain. Lai et al. 2019 is cited as the single-map
two-warp precursor; BiDAStereo is the aligned feature/cost precursor.

## Real compute

At 64x80 resolution, K=16, D=16, the right-edge comparison requires about
`9*K*K*D*H*W = 189 million` multiply-add terms per frame, before sampling and
message operations. The pilot's K=8,D=8 setting is about 24 million. Runtime,
training memory, and a K=8 accuracy/compute alternative are primary endpoints.
Chunked offset/j loops bound workspace but do not reduce arithmetic.

## Training

Train only PathEvidenceNet on SCARED d1--7 training clips. The candidate target
is distance-softened over supported modes. Optimize candidate CE plus a binary
selective-risk loss that rewards alternatives only when they beat the anchor;
no output smoothing loss and no SAV fine-tuning. The parameter-free failure is
the initialization/control, not discarded.

## Three experiment blocks and gates

### A. Non-oracle development

Train per-frame, one-step, and recursive variants with shared initialization and
identical data. Report candidate support, posterior mass on a correct prior
mode, risk--coverage, null rate, and paired clip/frame intervals.

**Stop** if recursive Quad-PATH does not improve both d4k3 and d5k1 without
material d3k3 degradation, or does not capture 25% of the oracle reduction left
after the strongest one-step control.

### B. Attribution and radiometric intervention

Compare all five matched controls, K=1/8/16, shuffled right time, wrong left
edges, and spatially smooth versus temporally incoherent right-view corruption.

**Go** only if Quad-PATH beats frozen SAV by at least 5% relative EPE and the
strongest matched control by at least 3%, improves Bad2, and its incremental
gain vanishes when the right temporal edge is shuffled. A global risk threshold
must keep easy-clip degradation below 0.5% relative.

### C. Locked transfer

Freeze everything on d1--7, then evaluate d8--9 and DRENDS with independent
motion-compensated temporal metrics, natural discrepancy/visibility strata,
runtime, memory, support, null, and fallback coverage. Open untouched subsets
only after the method is locked.

## Novelty and failure policy

Cycle consistency, candidate mixtures, and filtering are not individually new.
The narrow claim is selective inference over multiple anchored two-camera
temporal paths, with a null state, on a frozen high-performing video-stereo
model. If the one-step mixture or BiDA-style propagation matches the recursive
posterior, the method claim is rejected. No second foundation model or SAV
fine-tuning may rescue it.
