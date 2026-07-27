# Round 2 — Refined Proposal

## Working title

**Beyond Low-Pass Adaptation: Anchor-Relative Path Inference for Endoscopic
Stereo Video**

Method: **APCT** (Ambiguity-Preserving Correspondence Transport).

## Immutable problem anchor

Accurate and temporally stable endoscopic stereo video depth on SCARED
(datasets 1--7 development, 8--9 EndoDAV test) and DRENDS, with a mechanism
beyond fine-tuning, output filtering, and ensembling. The current SAV adaptation
soup plus low-frequency projection is retained as the fallback.

## One dominant contribution

APCT performs bounded Bayesian filtering over **anchor-relative disparity
corrections** and uncertain local tissue correspondences. The strong SAV video
estimate is never discarded. Counterfactual modes may replace it only when
cross-time frozen-feature evidence supports a persistent correction path.

This differs from the previous proposal in one physical point: APCT does not
assume raw disparity remains constant along a track. SAV already absorbs camera
motion, tissue motion, and global depth change. APCT transports only each
candidate's residual relative to that moving anchor.

## Mechanistic evidence

### Radiometric corruption

At correct SCARED correspondences, median left/right relative brightness
discrepancy is 12.5%, p90 is 58%, and 97.3% of the variance is spatially
varying. Error rises with discrepancy for SAV and SGBM.

### Persistent anchor-relative correction

Previous adaptation experiments show that 89.8% of output residual energy and
95.5% of its error-reduction utility are concentrated at low temporal
frequencies. A fixed Gaussian filter improves SCARED but worsens temporal
consistency on all five DRENDS seeds. The proposed explanation is that useful
corrections persist along local tissue paths, whereas image-coordinate filtering
mixes different material points and cannot choose among disparity modes.

### Candidate headroom

On the three d1--7 validation clips, using identical cached pixels and frozen
SAV VDA+fnet scores in a ±12 pixel bank:

| clip | SAV EPE | anchored K=8 oracle | K=8 recall@2 | anchored K=16 oracle | K=16 recall@2 | dense-range oracle |
|---|---:|---:|---:|---:|---:|---:|
| d3k3 | 0.239 | 0.194 | 99.97% | 0.191 | 100.00% | 0.190 |
| d4k3 | 2.567 | 1.076 | 82.45% | 0.493 | 94.58% | 0.252 |
| d5k1 | 3.258 | 1.367 | 76.77% | 0.623 | 92.80% | 0.337 |

K=16 preserves about 90% of the dense-range oracle reduction on both hard
clips; it is therefore the default. These are GT-evaluated upper bounds, not
method results.

## Exact state and recurrence

At feature location `p`, frame `t`, and candidate `k`, define

`delta_t^k(p) = d_t^k(p) - d_t^0(p)`,

where `d_t^0` is the immutable SAV anchor. Candidate zero and `K-1` distinct
frozen-feature correlation peaks form the state support.

### Fixed local correspondence distribution

The previous source location is `p+r`, with `r` in a fixed 3x3 neighborhood.
Using normalized frozen left SAV features,

`A_t(p,r) = logsoftmax_r(cos(F_t(p), F_{t-1}(p+r)) / tau_m)`.

Invalid boundaries have log-probability negative infinity. This is explicitly a
fixed local correspondence distribution, not a claim of “no flow.” Its maximum
is the matched best-warp control; its full distribution is what APCT
marginalizes.

### Anchor-relative transition distribution

For every previous candidate `j` and local correspondence `r`,

`G_t(p,r,j,k) = logsoftmax_k(`

`  -Charbonnier(delta_t^k(p)-delta_{t-1}^j(p+r)) / tau_delta`

`)`.

Raw disparity may change arbitrarily with the SAV anchor; only a proposed
correction is encouraged to persist.

### Continuation, reset, and observation

Let normalized `alpha_{t-1}(p,j)` be the previous posterior. The continuation
prior is

`C_t(p,k) = logsumexp_{r,j}[`

`  alpha_{t-1}(p+r,j) + A_t(p,r) + G_t(p,r,j,k)`

`]`.

Let `m_t(p)=max_r exp(A_t(p,r))`. A fixed reset probability

`beta_t(p)=clip(1-m_t(p), beta_min, beta_max)`

increases when local correspondence is ambiguous. The birth prior `B(k)` puts
one half of its mass on the safe anchor and distributes the other half uniformly
over counterfactuals. The predictive prior is

`P_t(p,k)=logaddexp(`

`  log(1-beta_t)+C_t(p,k),`

`  log(beta_t)+log B(k)`

`)`.

The only trainable component is a two-layer shared 1x1 emission scorer. It
consumes frozen per-candidate correlation, peak margin/width, anchor-relative
offset, anchor flag, left/right feature residual, and boundary validity:

`L_t(p,k)=s_theta(e_t(p,k))`.

The complete posterior is

`alpha_t(p,k)=logsoftmax_k(P_t(p,k)+L_t(p,k))`.

At `t=0`, `P_0=log B`. The reported disparity is the MAP candidate. If posterior
margin is below a validation-frozen threshold, inference deterministically
falls back to the anchor. The threshold is not used during training.

### Supervision outside support

Pixels with no candidate within 2 px of ground truth receive no candidate
selection loss. Their rate and anchor error are reported separately. They are
never relabelled as anchor-correct. At inference no GT support flag exists; the
fixed posterior-margin fallback decides whether APCT abstains.

## Complexity and implementation

Candidate extraction is one frozen feature pass plus `K` horizontal samples.
The recurrence is `O(9 K^2 H_f W_f)` per frame and stores `O(K H_f W_f)`
messages. For the current 256x320 diagnostic input, `H_f x W_f = 64x80`;
K=16 gives 11.8 million transition elements per frame if fully materialized.
The implementation instead loops over the nine offsets and incrementally
log-adds a `[K,K,H_f,W_f]` tensor, keeping peak transition workspace near 10 MB
in FP32 at this resolution. Training crops are 192x320. Runtime and memory are
mandatory endpoints.

SAV remains clip-based, so no end-to-end causal claim is made. APCT adds no
future frames beyond the identical SAV clip context used by controls.

## Training

Freeze all SAV parameters. Train only `s_theta` on SCARED d1--7 training clips
with cross-entropy to a distance-softened distribution over supported
candidates. Use no output temporal smoothness loss in the decisive experiment.
A parameter-free emission calibration is evaluated first; the learned scorer is
permitted only if that pilot leaves candidate-selection headroom.

## Closest-method boundary

The novelty is not top-K, sum-product, or local matching individually. It is the
anchor-relative correction posterior: a strong video model supplies a moving
depth gauge, and inference transports several possible corrections to that
gauge while marginalizing tissue correspondence uncertainty and retaining a
safe abstention state.

- BiDAStereo aggregates aligned raw features/costs and propagates a recurrent
  scene state. APCT transports explicit correction-mode identity relative to an
  immutable video anchor.
- Parameterized Cost Volume models a per-frame disparity mixture. APCT filters
  a temporal posterior over anchor-relative correction paths.
- A generic propagated local cost volume is the strongest structural control.
  It uses the same candidates and local correspondences but propagates
  observation scores after collapsing candidate identity at every frame.

## Three decisive experiment blocks

### A. Candidate/protocol audit

Recompute released SAV predictions and candidate features in one controlled
script rather than relying only on caches. Lock identical frames/pixels and
report K={1,4,8,16}, recall@1/2, oracle EPE/Bad2, anchor error, and support
failures per horizon. **Stop** if K=16 fails to preserve 85% of the dense-range
oracle EPE reduction on either hard validation clip or recall@2 falls below 90%.

### B. Attribution and endoscopic intervention

With identical frozen candidates and parameter budgets, compare:

1. anchor only and ordinary temporal smoothing;
2. per-frame K-way selection;
3. one-best-warp residual-history filtering;
4. matched local propagated cost volume that collapses identity;
5. APCT local-correspondence marginalization;
6. K=1, shuffled edges, wrong edges, and raw-disparity transition.

Apply spatially varying right-view log-gain/specular-like perturbations of
increasing strength to d1--7 clips while leaving GT geometry fixed. The
mechanistic interaction is predeclared: APCT's incremental advantage over both
per-frame selection and best-warp transport must grow with corruption strength
and with naturally observed correspondence discrepancy.

**Go** only if APCT beats frozen SAV by at least 5% relative EPE, the best
single-warp/local-cost control by at least 3%, improves Bad2, and captures at
least 25% of the *residual* oracle reduction left after the strongest per-frame
control on both hard clips. Shuffled/wrong edges must remove most of the
incremental APCT gain.

### C. Locked transfer

Freeze the complete method on d1--7. Evaluate the existing d8--9 protocol and
DRENDS with EPE/depth metrics, motion-compensated temporal error, runtime,
memory, and predeclared corruption strata. Open the untouched subsets only
after every choice is locked.

## Failure policy

If the audit fails, stop candidate transport. If APCT cannot beat the matched
local-cost and single-warp controls, it is standard temporal aggregation and is
rejected. No optical-flow network, second foundation model, joint SAV
fine-tuning, or broad hyperparameter search may be added to rescue it.

## Mathematical inspiration

Only the design intuition transfers: preserve constrained alternative
interpretations and their histories until evidence supports collapse. The paper
will not claim that poetry, wave kinetics, or Hilbert's sixth problem derives
the algorithm.
