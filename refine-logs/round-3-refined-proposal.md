# Round 3 — Refined Proposal

## Working title

**Close the Loop Before Collapsing the Match: Stereo-Temporal Path
Marginalization for Endoscopic Video**

Method name: **Quad-PATH** (Quadrilateral Path Hypothesis Marginalization).

## Immutable problem anchor

Accurate and temporally stable endoscopic stereo video depth on SCARED
(datasets 1--7 development, datasets 8--9 EndoDAV test) and DRENDS. The main
method must beat released and equal-supervision adapted SAV through a mechanism
beyond fine-tuning, output filtering, or ensembling. The current adaptation soup
plus low-frequency projection remains the fallback.

## One dominant contribution

Quad-PATH retains the frozen SAV disparity as an immutable candidate and
marginalizes a bounded posterior over stereo-temporal **quadrilateral
correspondence paths**. A candidate history is supported only when the same
local material point forms compatible left and right temporal trajectories.
This lets temporal evidence select a discarded stereo mode without assuming
that raw disparity, an anchor-relative residual, or one estimated motion warp is
constant.

## Why the previous transition was rejected

The direct premise probe follows current left features to a fixed 3x3
previous-frame neighborhood and uses previous GT only as a diagnostic:

| clip | current anchor EPE | previous raw-GT track EPE | previous residual applied to current anchor | residual correlation |
|---|---:|---:|---:|---:|
| d3k3 | 0.242 | 0.188 | 0.197 | 0.670 |
| d4k3 | 2.570 | 0.240 | 0.265 | 0.987 |
| d5k1 | 3.231 | 0.229 | 0.425 | 0.966 |

Anchor-relative corrections are persistent and highly predictive on the hard
clips, but raw GT disparity is still more stable. Therefore neither raw
disparity constancy nor residual constancy is defensible as the unique physical
transition. Both are controls, not the main model.

## Stereo-temporal quadrilateral

For current left pixel `p`, a local previous-left displacement `r`, current
disparity candidate `d_t^k(p)`, and previous candidate
`d_{t-1}^j(p+r)`, define the four image locations:

1. previous left: `p+r`;
2. current left: `p`;
3. current right: `q_t^k = p - (d_t^k(p), 0)`;
4. previous right:
   `q_{t-1}^{j,r} = p+r - (d_{t-1}^j(p+r), 0)`.

A correct history should make both temporal edges connect the same material:
`F_t^L(p)` should match `F_{t-1}^L(p+r)`, and `F_t^R(q_t^k)` should match
`F_{t-1}^R(q_{t-1}^{j,r})`. The stereo edges need not be photometrically
constant; they only define candidate locations.

This construction allows depth and disparity to change. It asks whether a
stereo candidate pair closes a two-camera/two-time correspondence loop.

## New transition viability evidence

Using frozen SAV VDA+fnet features and an oracle previous right location only
to test the proposed transition, the same K=16 current candidate bank gives:

| clip | anchor EPE | per-frame stereo-score top-1 | quadrilateral-loop top-1 |
|---|---:|---:|---:|
| d3k3 | 0.239 | 1.017 | 1.142 |
| d4k3 | 2.386 | 4.439 | **1.050** |
| d5k1 | 3.167 | 5.422 | **1.343** |

On hard clips, a correct previous path makes the right temporal edge highly
discriminative even though per-frame stereo ranking is poor. On the easy clip
it is worse than SAV, proving that unconditional temporal correction is unsafe
and motivating the immutable anchor plus evidence-based abstention. This remains
an oracle transition probe, not an end-to-end result.

## Exact normalized filter

### Candidate support

At every feature pixel, retain:

- candidate zero: frozen SAV disparity, never pruned;
- 15 distinct counterfactual peaks from a ±12 full-resolution-pixel bank scored
  by the same frozen SAV features.

K=16 recall@2 is 100.00%/94.58%/92.80% on d3k3/d4k3/d5k1 and captures about
90% of the dense-range oracle reduction on both hard clips.

### Left temporal correspondence

For `r` in the fixed 3x3 support,

`A_t(p,r)=logsoftmax_r(`

`  cosine(F_t^L(p), F_{t-1}^L(p+r)) / tau_L`

`)`.

This is explicitly a fixed local correspondence distribution.

### Candidate-history closure

Sample frozen right features at `q_t^k` and `q_{t-1}^{j,r}`. Define

`H_t(p,r,j,k)=logsoftmax_k(`

`  cosine(F_t^R(q_t^k), F_{t-1}^R(q_{t-1}^{j,r})) / tau_R`

`)`.

Given the normalized previous posterior `alpha_{t-1}`, the continuation is

`C_t(p,k)=logsumexp_{r,j}[`

`  alpha_{t-1}(p+r,j) + A_t(p,r) + H_t(p,r,j,k)`

`]`.

This retains previous candidate identity `j` and marginalizes both `j` and
uncertain left motion `r`.

### Reset, observation, and abstention

The predictive prior mixes continuation with a fixed anchor-heavy birth prior:

`P_t(k)=logaddexp(log(1-beta)+C_t(k), log(beta)+log B(k))`.

The decisive first implementation uses a validation-frozen scalar beta, not an
occlusion interpretation. Confidence-dependent reset is an ablation only.

The sole trainable component is a shared two-layer 1x1 emission scorer over
frozen per-candidate stereo score, margin/width, anchor flag, offset, and
feature residual:

`alpha_t(k)=logsoftmax_k(P_t(k)+s_theta(e_t^k))`.

At t=0, `P_0=log B`. Output is the MAP candidate. A posterior-margin threshold,
frozen on d1--7 validation, returns the SAV anchor when evidence is weak.
Reset rate, fallback rate, and conditional errors are always reported.

Unsupported GT pixels receive no candidate-selection loss and are reported
separately. No causal deployment claim is made beyond SAV's identical clip
context.

## Strongest fair controls

Every control receives identical frozen candidates, features, K, local support,
birth prior, reset, emission scorer capacity, and fallback policy:

1. **Per-frame selector:** `alpha_t=softmax(s_theta(e_t))`.
2. **Single-path filter:** use previous MAP `j*` and maximum left match `r*`;
   score current k with the corresponding right temporal edge.
3. **Index-aligned propagated cost:** keep a K-bin tensor but assume current bin
   k corresponds to previous bin k:

   `C_index_t(p,k)=logsumexp_r[`

   `  alpha_{t-1}(p+r,k)+A_t(p,r)`

   `]`.

   Apply the same reset/emission posterior. This is a matched generic local
   cost-propagation baseline; it transports costs but lacks pairwise
   quadrilateral closure across arbitrary `(j,k)`.
4. **Raw-disparity and anchor-residual filters:** replace `H` by normalized
   Charbonnier compatibility in the corresponding coordinate.
5. **Quad-PATH:** full pairwise right-edge closure and motion marginalization.

BiDAStereo remains a separate full-model reference, not a parameter-matched
ablation.

## Complexity

The full transition is `O(9 K^2 H_f W_f)` per frame and message memory is
`O(K H_f W_f)`. For 256x320 input and 64x80 features, K=16 produces 11.8
million pairwise elements per frame. Looping over the nine offsets and
incrementally applying log-add-exp bounds transition workspace near 10 MB FP32
per offset. Runtime and peak memory are primary feasibility outputs.

## Training

Freeze SAV. Train only the emission scorer on SCARED d1--7 training clips using
cross-entropy to a distance-softened supported-candidate target. No temporal
smoothness loss and no backbone fine-tuning are allowed in the decisive
mechanism experiment.

## Three decisive experiment blocks

### A. Recomputed support and path premise

Generate SAV outputs and features in one controlled script on all d1--7 train
and validation clips. Report paired clip/frame intervals for candidate recall,
oracle EPE/Bad2, quadrilateral ranking, reset/fallback strata, and natural
radiometric discrepancy. **Stop** if K=16 does not retain 85% of dense-range
oracle reduction on hard validation clips or if loop ranking lacks hard-clip
headroom beyond per-frame ranking.

### B. Mechanism attribution and controlled intervention

Run the five matched controls above plus shuffled time/right features and K=1.
Apply temporally smooth, spatially varying right-view radiometric fields of
increasing strength while leaving geometry fixed. Also test temporally
incoherent corruption as a declared failure regime.

**Go** only if Quad-PATH beats frozen SAV by at least 5% relative EPE, the
strongest matched control by at least 3%, improves Bad2, and captures at least
25% of the oracle reduction remaining after that control. Shuffling the right
temporal edge must remove most of the incremental gain. Under smooth
cross-view corruption, Quad-PATH-minus-control must increase; under incoherent
corruption, fallback must prevent meaningful degradation.

### C. Locked transfer

Freeze all choices on d1--7. Evaluate d8--9 EndoDAV and DRENDS, including
motion-compensated temporal error from an independent correspondence source,
runtime, memory, candidate coverage, and predeclared hard strata. Only then open
the reserved untouched subsets once.

## Novelty boundary

Top-K, local matching, and sum-product are not claimed as new. The claimed
object is an anchored posterior over paired left/right temporal paths: a
candidate survives only when it closes a stereo-temporal quadrilateral.
BiDAStereo aligns and aggregates multi-frame costs/features; Parameterized Cost
Volume models per-frame mixtures; neither explicitly retains arbitrary `(j,k)`
candidate histories and scores their second-camera temporal closure while
marginalizing the first-camera motion.

## Failure policy

If a single-path or index-aligned cost filter matches Quad-PATH, the
quadrilateral-history claim is rejected. No extra motion network, second
foundation model, joint SAV tuning, or broad hyperparameter search may rescue
it. The adaptation fallback remains separately publishable empirical evidence.

## Mathematical inspiration

Only the disciplined intuition transfers: preserve several constrained path
interpretations and collapse them only when a closed evidence chain selects
one. No claim is made that poetry or Hilbert's sixth problem mathematically
derives the method.
