# Research Proposal: Posterior-Marginalized Residual Epipolar Geometry

## Problem Anchor

- Bottom-line problem: obtain a large, defensible accuracy improvement for
  endoscopic stereo video, sufficient for a doctoral thesis under hostile
  review.
- Must-solve bottleneck: improve stereo correspondence rather than hide weak
  results behind generic temporal or theoretical machinery.
- Non-goals: another generic video backbone transplant, output smoothing,
  post-hoc rescue, or an unmeasured endoscopic premise.
- Constraints: four GPUs; seed 0 pilots first; d8/d9 untouched; mature modules
  reused when appropriate; failed gates are closed rather than expanded.
- Success condition: a descriptor-independent, block-stable physical residual
  must improve complete frozen SAV before any trainable/posterior mechanism.

## Thesis and Novelty Boundary

Established work already predicts point rotations/homographies from correlation
or semi-dense matches and applies them before stereo. The candidate contribution
is narrower:

> Maintain a calibrated causal posterior over residual rotation and marginalize
> it inside AAPC, so uncertain endoscopic evidence receives an oriented
> epipolar support whose width contracts with sequence evidence.

This differs from Kumar CVPR 2024, Gong CVPR 2025, and Liu CVPR 2025 only if it
beats the same posterior mean as a point correction, with gains concentrated
in high-calibration-uncertainty strata. Bayesian averaging alone is not novel.

## Phase A: Residual-Rotation Measurement

### Exact Coordinate Contract

Let a source image of size `(W0,H0)` be resized to `(Wc,Hc)` with
`align_corners=False`. Define

`A_c = [[sx,0,sx/2-1/2],[0,sy,sy/2-1/2],[0,0,1]]`,

where `sx=Wc/W0`, `sy=Hc/H0`. With the right rectified intrinsic
`K_r=P2[:3,:3]`, use `K_c=A_c K_r`.

At a feature scale `(Wf,Hf)`, define the same pixel-center transform `A_f` from
canvas to feature coordinates and `K_f=A_f K_c`. This is equivalent to
conjugating the canvas homography:

`H_f=A_f H_c A_f^{-1}=K_f R K_f^{-1}`.

`R` maps an observed right-camera ray into the nominal rectified right-camera
frame. Thus the forward coordinate map is

`q_nom = pi(H_f q_obs)`.

`grid_sample` is an inverse sampler: to construct corrected nominal right
features at `q_nom`, it samples the observed tensor at

`q_obs = pi(H_f^{-1} q_nom)`.

Coordinate-ramp tests must verify both directions at the canvas and all three
SAV feature scales before any metric is computed.

### Two-Dimensional Profile Measurement

At a GT horizontal anchor, evaluate the frozen fused-SAV and independent
gradient-ZNCC score surfaces over

- `dx in [-4,4]` input pixels, step 0.25;
- `dy in [-3,3]` input pixels, step 0.25.

For each `dy`, use the preregistered profile score
`P(dy)=max_dx S(dx,dy)`. Let `(dx*,dy*)` be the joint peak and define the
observed right coordinate

`q_obs=(x-d+dx*, y+dy*)`.

Fit rotation by minimizing only the Huber vertical rectification residual

`e_y(omega)=y_left-pi_y(K_c Exp([omega]_x) K_c^{-1} q_obs)`.

The horizontal peak locates `q_obs`; its disparity residual is never forced to
zero and never enters the rotation loss. Hence horizontal GT error is profiled
out rather than mislabeled as calibration.

### Synthetic Identifiability

Synthetic tests use known-zero pairs, not unmodified real stereo:

1. Construct a right view from each left frame with a known horizontal shift
   and valid crop. Its physical residual rotation is exactly zero.
2. Apply a known rotational homography once in the image domain to the right
   view, then re-extract SAV and ZNCC descriptors. Never warp both image and
   feature.
3. Test median vertical magnitudes 0, 0.25, 0.5, and 1.0 pixels in both signs.
4. Independently perturb the supplied horizontal anchor by
   `{-1,-0.5,0,0.5,1}` pixels and include oblique-gradient image regions. A
   zero-rotation pair must remain below 0.10-pixel fitted median magnitude.
5. Require correct rotation sign and recovered field RMSE below
   `0.2 * injected_magnitude + 0.05` pixel.
6. Swap views and verify the analytically inverted forward map and sampler
   pullback.

The real-pair estimate has no artificial `<0.10 px` identity requirement.
Synthetic injection on a real pair is assessed as recovery of the injected
increment relative to that pair's pre-injection estimate.

### Separated Block Transfer

Use training sequences `d1_k1`, `d2_k1`, `d5_k2` and fixed blocks
`[0,10)`, `[20,30)`, `[40,50)`, `[60,70)`.

For each target block, fit rotations independently on the other three source
blocks and aggregate the three rotation vectors by a fixed component-wise
median. Evaluate once on the target. This produces exactly four target-block
clusters per sequence, not twelve ordered-pair samples.

Uncertainty uses a hierarchical bootstrap: resample the three sequences first,
then resample the four target blocks within each sampled sequence. Pixel-level
confidence intervals and binomial tests are forbidden.

### Masks and Diagnostics

Exclude invalid disparity, a four-feature-pixel boundary, the top 10%
disparity-gradient band, and the bottom 20% profile-margin pixels. Report
boundary, low-margin, texture, and frame-index strata, but they are diagnostic
rather than separate vetoes. Field agreement uses:

- rotation-parameter distance normalized by fit covariance;
- vector-field RMSE;
- mean vector angular agreement when field magnitude exceeds 0.1 pixel.

Pearson correlation is not used for near-constant fields.

### Controls

Hard controls:

- zero rotation;
- sign-inverted rotation;
- within-source-block correspondence-association shuffle before fitting;
- SAV-fit evaluated by ZNCC and ZNCC-fit evaluated by SAV.

Cross-sequence transfer, per-frame fits, boundary strata, and texture strata are
reported only for localization. Cross-sequence transfer is not required to fail
because multiple sequences may share the same physical rig/calibration.
Within-sequence source rotations are not shuffled because a shared rotation
should transfer.

### Phase-A Gate

Advance only if:

1. all zero, injected, horizontal-jitter, image-domain, and swap synthetic
   recovery checks pass;
2. SAV-to-ZNCC and ZNCC-to-SAV cross-block fields have vector RMSE at most
   0.25 pixel and compatible rotation parameters in all three sequences;
3. relative to zero, each descriptor direction improves correct-horizontal
   top-1 by at least 3 points and pairwise accuracy by at least 2 points in
   every sequence;
4. association-shuffled and sign-inverted fits retain at most 20% of the
   primary macro top-1 gain;
5. fitted real field magnitude exceeds twice the hierarchical cluster
   uncertainty and does not increase monotonically over the four frame blocks.

No field-family, descriptor, range, or threshold sweep follows a failure.

## Phase B: Complete Frozen-SAV Oracle Gate

Only after Phase A passes, insert the cross-block fitted physical pullback into
all three AAPC scales and run complete frozen SAV on each target block.

Compare:

- zero correction;
- the fitted physical point correction;
- sign-inverted correction;
- association-shuffled fitted correction;
- a compute-matched zero-centered vertical strip.

The fitted point correction must improve EPE by at least 0.04 pixel and 3%,
improve Bad2, and improve all three sequences. It is the tested oracle and is
not duplicated as its own baseline.

## Phase C: Causal No-GT Rotation Posterior

Only after Phase B:

1. Accumulate prefix lengths `1,2,4,6,8,10` frames.
2. Center local 2D match surfaces on frozen SAV disparity with fixed horizontal
   nuisance range +/-8 pixels.
3. Keep mutual matches with vertical rectification residual below 1 pixel,
   fixed profile margin, valid boundary, and nondegenerate Jacobian. Legal
   horizontal disparity is never penalized.
4. At each prefix length, use the previous posterior as a Gaussian prior and
   run five fixed Huber Gauss-Newton iterations from its mean.
5. Estimate residual scale by fixed MAD, and compute a robust sandwich
   covariance `(J'WJ+Sigma0^-1)^-1 J' diag(psi^2) J
   (J'WJ+Sigma0^-1)^-1`.
6. Use a zero-mean 0.5-degree isotropic initial rotation prior. Reject to the
   exact zero field if condition number exceeds `1e6` or predicted median
   vertical standard deviation exceeds 0.25 pixel.
7. Freeze the length-10 posterior for suffix inference.

Synthetic rotations must show nominal 50/80/95% parameter-coverage error within
10 percentage points. Matching score temperature is fixed only by this
synthetic coverage calibration and never retuned on real metrics.

The no-GT posterior mean must improve all three sequences and retain at least
40% of Phase-B oracle EPE gain. This is deliberately below the later posterior
gate and does not consume most available headroom.

## Phase D: Posterior-Marginalized AAPC

Use a fixed sigma-point rule for the three-dimensional Gaussian posterior. For
each AAPC candidate:

`C_bar(x,d)=log sum_k w_k exp(C(x,H(omega_k)q(d))/tau)`.

`tau` is the synthetic-calibrated score temperature from Phase C. The posterior
is updated at prefix lengths `1,2,4,6,8,10`; its uncertainty-shaped epipolar
support must contract under accumulating evidence.

Compare with identical prefix matches and SAV weights:

- posterior mean as a point correction;
- equal-count sigma points around zero;
- an isotropic covariance with matched trace;
- the fitted covariance with shuffled eigenvector orientation.

Advance beyond seed 0 only if posterior marginalization improves EPE over the
posterior mean on every sequence, improves macro EPE by at least 0.04 pixel and
3%, has hierarchical cluster-bootstrap gain lower bound above zero, and its
gain is larger in preregistered high-uncertainty than low-uncertainty blocks.
The earlier 70%-oracle/half-total-gain contradiction is removed.

## Stop Rule

Only Phase A is eligible for implementation after reviewer authorization.
Phase B, C, and D each require the preceding frozen gate. d8/d9, multiple seeds,
and four-GPU training remain prohibited until all mechanism gates pass.
