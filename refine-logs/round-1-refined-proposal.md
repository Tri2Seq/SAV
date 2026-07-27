# Round 1 — Refined Proposal

## Working title

**Do Not Collapse the Match: Anchored Path Marginalization for Endoscopic Stereo
Video**

Method name: **APCT**.

## Immutable problem anchor

The target is accurate and temporally consistent stereo endoscopic video depth.
SCARED datasets 1--7 are the sole training/development source; datasets 8--9
follow the EndoDAV test split. DRENDS is secondary. APCT must improve released
SAV and an equal-supervision adapted SAV through a mechanism that is not
ordinary fine-tuning, checkpoint ensembling, or output smoothing. The existing
short-adaptation soup plus low-frequency projection remains a fallback.

## One dominant claim

Endoscopic stereo evidence is often locally multimodal because view-dependent
illumination corrupts the correct left/right match. A video matcher fails when
it collapses those alternatives into one disparity before independent temporal
evidence arrives. APCT therefore retains the SAV solution as a non-prunable
anchor, proposes a few counterfactual disparities from the same frozen
correlation features, and marginalizes joint disparity and local tissue-motion
paths over time before selecting a MAP disparity.

## Pre-existing evidence and audited limitation

At ground-truth SCARED correspondences, median relative left/right brightness
discrepancy is 12.5%, p90 is 58%, and 97.3% of the variance is spatially
varying. Learned SAV and SGBM errors both rise with this discrepancy.

The first candidate probe uses only the three EndoDAV validation clips and
frozen SAV VDA+fnet features. Within ±12 full-resolution pixels of the cached
SAV estimate, the range oracle EPE is 0.190/0.252/0.337 on d3k3/d4k3/d5k1.
Keeping SAV as the anchor plus seven feature-ranked counterfactuals gives oracle
EPE 0.194/1.076/1.367 versus SAV 0.239/2.567/3.258. This is headroom, not an
algorithm result. Before training, it must be reproduced using identical
frames, masks, information visibility, and candidate availability, with
per-horizon recall and Bad2.

## Exact method

### Frozen candidate construction

At feature pixel `p` and frame `t`, let `d_t^0(p)` be the frozen SAV disparity,
rescaled to feature resolution. Candidate zero is always retained. A dense
local disparity bank centered on `d_t^0` is scored using the same frozen
VDA+fnet stereo features. One-dimensional non-maximum suppression selects
`K-1` distinct alternatives. Thus

`D_t(p) = {d_t^0(p), d_t^1(p), ..., d_t^{K-1}(p)}`.

The default audit uses `K=8` and ±12 full-resolution pixels. No candidate uses
ground truth, a second model, or another checkpoint.

### Fixed local-motion support

APCT does not predict optical flow. For every current feature pixel `p`, the
previous source location is a discrete latent variable

`r in N = {(-1,-1), ..., (1,1)}`.

Its fixed appearance log-likelihood is

`a_t(p,r) = cosine(F_t^L(p), F_{t-1}^L(p+r)) / tau_m`,

where `F^L` is the frozen normalized left SAV feature. Out-of-bounds edges have
negative infinite weight. A mutual-softmax confidence downweights diffuse
appearance matches. The support, temperature, and confidence rule are frozen on
d1--7 validation; no motion network is introduced.

### Joint path posterior

For current candidate `k`, previous candidate `j`, and local displacement `r`,
the fixed geometric transition is

`g_t(p,r,j,k) = -rho(d_t^k(p)-d_{t-1}^j(p+r)) / tau_d`,

with a Charbonnier `rho`. The only trainable component is a shared two-layer
1x1 emission scorer `s_theta` applied independently to each current candidate.
Its inputs are current frozen correlation score, peak margin, peak width,
candidate offset from the anchor, anchor flag, feature residual, and
out-of-bounds flag. It cannot invent a disparity or motion.

The bounded sum-product message is

`alpha_t(p,k) = ell_theta(t,p,k) +`

`  logsumexp_{r in N, j in [0,K)} [`

`    alpha_{t-1}(p+r,j) + a_t(p,r) + g_t(p,r,j,k)`

`  ]`.

A fixed reset/birth term competes with the transported message so occlusion or
newly visible tissue cannot inherit arbitrary history. Messages are normalized
over `k` at every frame, so memory is `O(KHW)` and no path tree grows with
video length.

The output is the highest-posterior candidate (MAP), not the mean of separated
modes. Posterior entropy and credible-set coverage are diagnostic outputs only.

### Information visibility

APCT adds a one-sided recurrence using frames `t-1` and `t`, but SAV itself is a
clip-based video model and its frozen features may already contain within-clip
context. Therefore the paper does **not** claim end-to-end causal inference.
The fair claim is that APCT introduces no future information beyond the same
SAV clip supplied to every compared method. A strictly streaming SAV variant is
outside the core contribution.

### Training

SAV is frozen. For every valid pixel whose candidate bank has a candidate within
the declared support, a soft target is formed from distance to ground-truth
disparity and the emission scorer is trained with cross-entropy on the
transported posterior. Pixels outside candidate support remain assigned to the
anchor for safety and are reported separately. No temporal smoothness loss is
used in the first decisive run; otherwise the reviewer could attribute gains to
ordinary smoothing.

## Why this is not the closest alternatives

- Unlike **BiDAStereo**, which aligns neighboring cost volumes/features using a
  motion estimate and propagates an aggregated state, APCT explicitly retains
  candidate identity and sums over several possible tissue motions and
  disparity histories. The matched one-warp control is mandatory.
- Unlike **Parameterized Cost Volume**, APCT's claimed object is not a
  per-frame multimodal distribution. It is a recurrent posterior over
  correspondence paths.
- Unlike an HMM applied after prediction, candidate likelihoods come from one
  frozen SAV correlation source and the spatial transition variable is jointly
  marginalized. Still, sum-product itself is standard; novelty depends on the
  anchored candidate/path formulation and endoscopic mechanism evidence.
- Unlike smoothing, APCT can replace the anchor with a distinct disparity mode.
  K=1 and posterior-over-output-residual controls test this directly.

## Three decisive experiment blocks

### A. Candidate and protocol audit

On d1--7 validation only:

1. enforce identical pixels, frames, masks, and clip context for all K;
2. report candidate inclusion within 1/2 px, oracle EPE/Bad2, per-frame horizon,
   anchor inclusion, and failures outside ±12 px;
3. compare native SAV combined features, fnet only, and immediately available
   recurrent correlation features without tuning the test split.

**Stop** if anchored K=8 does not retain at least 95% of pixels within 2 px or
does not reduce oracle EPE by at least 30% on both hard validation clips.

### B. Mechanism separation

Using the same frozen SAV and candidate banks:

1. anchor-only SAV;
2. per-frame learned K-way selection;
3. K-history using one best local warp;
4. K-history with fixed 3x3 local-motion marginalization;
5. parameter-matched residual selector;
6. wrong/shuffled temporal edges and K=1 controls.

Primary endpoints are EPE and motion-compensated temporal error; Bad2, depth
MAE, AbsRel, entropy calibration, runtime, and memory are secondary.

**Go** only if local-motion marginalization beats one-warp by at least 3%
relative EPE, frozen SAV by at least 5%, improves rather than merely preserves
Bad2, and loses most of its incremental gain under wrong/shuffled edges.
Additionally, learned inference must realize at least 25% of the anchored
top-8 oracle EPE reduction on both d4k3 and d5k1.

### C. Locked transfer

Freeze K, support, temperatures, scorer, checkpoint, and all thresholds on
d1--7. Then evaluate the existing d8--9 protocol and DRENDS; the reserved
untouched subsets remain closed until the complete method is frozen.

The claim survives only if the improvement direction transfers to both domains,
temporal consistency does not regress, and the relative gain in predeclared
high radiometric-discrepancy/low-correlation-margin strata is larger than in
easy strata.

## Reviewer-facing failure policy

If the audited candidate set lacks the correct mode, APCT is stopped. If it has
headroom but learned path inference cannot capture 25% of it, the hypothesis is
rejected rather than rescued with a motion network, extra foundation model,
joint backbone fine-tuning, or broad hyperparameter sweeps. Fine-tuned APCT is
only a post-mechanism performance variant after frozen-backbone success.

## Relationship to the mathematical inspiration

The connection is an informal design principle only: preserve constrained
ambiguity instead of forcing an early unique interpretation, keep a ledger of
plausible microscopic histories, and compress it into a bounded state. No claim
is made that poetry, wave kinetics, or Hilbert's sixth problem derives APCT.
