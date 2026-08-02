# Round 1 Refinement: Sparse Temporal Posterior Filtering

## Decision

Retain the delayed-commitment thesis, but replace the original PGEM bundle with
one auditable state transition. The accuracy backbone is PPMStereo. The new
mechanism is **Causal Sparse Evidence Accumulation (CSEA)**; the paper-level
system remains provisionally named EndoPGEV until the mechanism passes.

The runtime input remains rectified stereo RGB video only. Datasets1--7 may be
used for training and internal development. Datasets8--9 are not instantiated
until the method, checkpoint rule, and all hyperparameters are frozen.

## What Was Deleted

- No unrestricted per-mode token `z`.
- No Geometry Evidence Masking.
- No free-form evidence embedding into the decoder.
- No LoRA, IGEV teacher, calibration loss, output fusion, or second model.
- No learned deformable transport in the first causal test.
- No differentiable pruning or learned merge operator.

These deletions make it impossible for useful history to bypass the explicit
disparity posterior.

## Exact State and Tensor Graph

At one coarse resolution, each pixel retains four atoms:

`M_t[b,y,x,k] = (mu_t[b,y,x,k], ell_t[b,y,x,k])`, with `K=4`.

- `mu`: disparity coordinate in coarse pixels, shape `[B,H,W,4]`.
- `ell`: scalar accumulated log evidence, shape `[B,H,W,4]`.
- There is no other persistent tensor owned by CSEA.

For each stereo pair, normalized PPMStereo features `F_L,F_R` form one
epipolar likelihood tensor

`C_t[b,y,x,d] = <F_L[b,:,y,x], F_R[b,:,y,x-d]>`.

Non-maximum suppression along `d`, hard top-4, and a three-point parabolic fit
produce current atoms `(mu_obs, ell_obs)`. This volume is constructed once per
frame, not once per decoder iteration.

For the zero-parameter causal pilot, a local cosine correspondence between
adjacent left features gives one soft-argmax spatial displacement `u_t(x)`.
All four previous atoms are spatially warped by `u_t`; their disparity
coordinate is initially unchanged. Transported and current atoms form an
eight-atom union. Each is linearly sampled in `C_t`, transported weights are
updated by addition of current log likelihood, modes within one coarse bin are
merged by log-sum-exp, and hard top-4 restores the budget:

`ell_t^k = ell_{t-1}^k + C_t(x, mu_tilde_t^k)`.

The normalized posterior MAP is the only CSEA output passed to the unchanged
PPMStereo coarse initializer. The existing PPMStereo decoder then performs its
ordinary coarse-to-fine refinement.

## Why This Is Not Temporal Cost Aggregation

SAV, BiDAStereo, TC-Stereo, CODD, Stereo Matching in Time, and PPMStereo carry
features, costs, hidden states, or a selected disparity. CSEA's historical
state is restricted to probability mass on an explicit physical variable.
It cannot carry appearance. Multiple mutually exclusive disparities coexist;
every atom survives only by current-pair stereo revalidation; accumulated
likelihood may reverse the winning basin before the decoder sees a disparity.

Parameterized Cost Volume is the closest representation-level predecessor: it
uses a per-frame multi-Gaussian parameterization of disparity space. CSEA's new
operation is temporal Bayesian filtering of sparse modes, including transition,
observation update, mode birth, mass-conserving merge, and fixed-budget
compression.

This boundary is falsifiable. If `K=1`, resetting historical weights, or
shuffling historical weights matches the full method, the novelty claim fails.

## Evidence Gates

### Gate 0: zero-training support

Use the exact intended PPMStereo feature source on development clips from
datasets1--7. Measure top-4 oracle EPE and recall within 1/2/4 pixels on the
same valid pixels as the PPMStereo prediction. The direction is stopped unless
the candidate support has material headroom below PPMStereo.

Four single-run probes are assigned one GPU each:

1. stride 16 with PPMStereo's temporal stereo feature transform;
2. stride 8 with the same transform;
3. stride 4 with the same transform;
4. stride 8 with framewise features.

This is representation selection, not a test-set or seed sweep. Datasets8--9
remain untouched.

### Gate 1: seed-0 causal mechanism

After choosing one support representation, use a preregistered internal split
within datasets1--7. Compare only:

- current-frame posterior, no accumulation;
- K=1 accumulation;
- K=4 with historical evidence reset;
- full K=4 accumulated posterior.

Primary endpoints are EPE, Bad2, DTCE, latency, and peak memory. The sole
mechanism diagnostic is mode recall and the frequency of verified basin
reversal events.

### Gate 2: learned transition only if needed

If fixed feature transport preserves modes but does not resolve enough basins,
add one candidate-specific `(delta_x,delta_y,delta_d,reliability)` transition
head. No other module changes. If fixed transport loses support, first repair
the state geometry; do not hide failure behind a large learned block.

### Final evaluation

Once the architecture, training schedule, internal selection rule, and
checkpoint are frozen, train the designated final model with the allowed
datasets1--7 data and evaluate once on valid video sequences in datasets8--9.
Static one-frame d8k4/d9k4 are excluded from video metrics.

## Promotion Criteria

- Candidate oracle materially below the strongest PPMStereo baseline.
- Full K=4 beats current-only, K=1, and reset controls in EPE and Bad2.
- DTCE does not regress.
- Verified basin reversals occur at nontrivial frequency and explain the gain.
- Added computation has a measured bounded cost; the first implementation is
  one volume per frame and four scalar modes only.

## Immediate Artifact

`evaluation/probe_ppm_sparse_posterior.py` implements Gate 0 against the
released PPMStereo checkpoint. It extracts non-maximum-suppressed local modes,
performs subpixel peak fitting, and reports matched PPMStereo and oracle metrics.
