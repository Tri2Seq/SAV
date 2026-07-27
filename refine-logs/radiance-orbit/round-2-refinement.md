# Round 2 Refinement

## Problem Anchor

Estimate accurate and temporally stable metric depth from stereo endoscopic
video. Use SCARED datasets 1--7 for training and datasets 8--9 for testing
following the EndoDAV split, with DRENDS as the secondary transfer benchmark.
Start from the released Stereo Any Video checkpoint and preserve its natural
video prior. The required advance is a mechanism that beats both released SAV
and equal-budget long SCARED fine-tuning; it may not rely on a test-time teacher,
checkpoint ensemble, oracle gauge, or output filter.

## Anchor Check

- Original bottleneck: strong SAV still shares a radiance-discrepancy-linked
  local matching failure with static stereo methods, while ordinary SCARED
  fine-tuning explains most of the currently measured gain.
- Why the revised method still addresses it: it changes only the local matching
  metric and trains correct candidate ordering in the hardest sampled
  surface-coupled radiance environment.
- Reviewer suggestions rejected as drift: no learned renderer, normals/BRDF
  estimator, temporal module, teacher, or output operation is added.

## Simplicity Check

- Dominant contribution: empirical worst-environment supervision of exact
  center-pixel candidate similarities under one statistically fitted,
  surface-coupled view-asymmetric radiance set.
- Components removed: continuous-set guarantee, physical-renderer language,
  Middlebury sampling, projected ascent, pairwise consistency, feature/output
  distillation, candidate head, and extra temporal loss.
- Why this is the smallest adequate route: one rank-8 linear map is the only
  trainable component; the candidate object is read directly from AAPC.

## Changes Made

### 1. Candidate sign and feature dimension

- Reviewer said: the correct candidate is \(b^\star=\epsilon\).
- Action: fixed it before this round: \(x+b-f_0=x-d_{\rm GT}\) implies
  \(b^\star=\epsilon\).
- Pushback: the reviewer described a \(192\times192\) metric, but local code
  shows 32 VDA channels concatenated with 96 fnet channels, hence the actual
  feature and linear map are \(128\times128\).

### 2. Empirical rather than continuous-set DRO

- Reviewer said: max over finite \(K\) cannot support a continuous uncertainty
  supremum.
- Action: define only a finite empirical ambiguity set and a finite-\(K\)
  misordering bound. The pilot is now called sampled SCR-DRO.
- Impact: no claim is made outside the sampled, fitted environment family.

### 3. Common masks and identical hard-sample selection

- Reviewer said: environment-specific masks and unmatched hard selection could
  create an artificial advantage.
- Action: use the intersection mask across clean and all \(K\) environments;
  reject a sampled environment set if it retains under 70% of clean candidate
  support. Both SCR-DRO and augmentation-only controls use the same
  stop-gradient worst-index selection based on candidate loss.

### 4. Exact two-pass implementation and initialization test

- Reviewer said: define the argmax and adapter-gradient behavior.
- Action: score \(K\) environments without recurrent graphs, stop-gradient
  select the worst clip, then re-encode and run clean plus selected-worst
  recurrent branches. At initialization only \(B\) must have nonzero gradient;
  \(A\) is checked after one \(B\) update.

## Revised Proposal

# Research Proposal: Sampled SCR-DRO

## Title

**Sampled Surface-Coupled Radiance DRO for Endoscopic Stereo Video**

## Problem Anchor

Estimate accurate and temporally stable metric depth from stereo endoscopic
video. Use SCARED datasets 1--7 for training and datasets 8--9 for testing
following the EndoDAV split, with DRENDS as the secondary transfer benchmark.
Start from the released Stereo Any Video checkpoint and preserve its natural
video prior. The required advance is a mechanism that beats both released SAV
and equal-budget long SCARED fine-tuning; it may not rely on a test-time teacher,
checkpoint ensemble, oracle gauge, or output filter.

## Measured Starting Point

Released SAV scores 1.616 px EPE on the used d8--9 protocol; the current
single-model adapted fallback is about 1.538 px. At correct SCARED
correspondences, median/p90 left-right brightness discrepancy is 11.8%/45.8%,
and 97.3% of log-ratio variance is spatially varying. Four stereo methods show
the same monotonic error increase with this discrepancy over 98.95M shared
pixels. A smooth asymmetric radiance field gives small positive SCARED and
DRENDS transfer during training, but generic invariant costs, candidate
transport, feature normalization, and post-correlation adapters have failed.

The closest current methods already cover geometry-consistent adverse stereo
generation (RobuStereo and AquaStereo), clean/adverse same-disparity training
and output distillation (RoSe), target distribution sharpening (CMD), and
generative static-stereo ambiguity (StereoFlow). The remaining question is not
whether augmentation, LoRA, or ambiguity modeling helps in general. It is
whether a matcher can retain the correct *local correspondence ordering* when
the same wet surface point has bounded but unequal left/right radiance.

## Hypothesis

Geometry determines the correct correspondence under a radiance intervention;
it does not determine a learned similarity's ordering or confidence. Sampled
SCR-DRO trains the desired ordering:

> Under a statistically fitted, geometry-preserving and view-asymmetric
> endoscopic radiance family, minimizing the worst sampled local
> candidate-misordering surrogate improves a frozen video stereo matcher beyond
> identical hard-radiance augmentation with disparity supervision alone.

The hypothesis is rejected if the candidate loss improves but final EPE does
not, or if the gain survives shuffled surface transport.

## Radiance-Inspired Surface-Coupled Environments

For each labeled SceneFlow or SCARED training clip, define all perturbation
fields on the left surface chart:

\[
  \nu_t(p)=\{u_t(p),v^L_t(p),v^R_t(p),s^L_t(p),s^R_t(p),c_t\}.
\]

- \(u_t\): shared low-frequency diffuse/response field.
- \(v^L_t,v^R_t\): bounded view-specific illumination residuals.
- \(s^L_t,s^R_t\): sparse soft highlight lobes on the same surface support,
  with different amplitudes and bounded view offsets.
- \(c_t\): monotone response and clipping coefficients.

Training disparity forward-warps the surface variables to the right chart;
frontmost disparity resolves collisions. This preserves the label and couples
the two views to the same surface point without enforcing brightness
constancy. Low-dimensional coefficients follow bounded AR(1) trajectories
through a clip. This is parameter coherence, not a claim of material-point
transport through time.

Parameter bounds are fitted once from SCARED d1--7 train statistics:
left/right log-ratio quantiles, post-global residual spectrum, saturation rate,
soft-highlight area/size, and temporal autocorrelation. The construction is a
radiance-inspired statistical uncertainty model, not a BRDF renderer.

It passes its data gate only if it matches held d1--7 statistics better than
global jitter and the existing image-plane log-gain field while leaving every
disparity label and frame order unchanged.

## Exact Candidate-Evidence Interface

SAV concatenates 32 VDA matching channels and 96 convolutional matching
channels, so \(F\in\mathbb R^{128}\). At each scale use the AAPC sampler
convention and one shared training anchor

\[
  f_0=d_{\rm GT}+\epsilon,\qquad \epsilon\in\{-4,\ldots,4\}.
\]

In the wide AAPC layout, retain only center-left offset \(a=0\), channels
36--44 inside each 81-channel feature group. Average the four group
correlations to obtain nine raw candidate evidence similarities
\(e_k(p,b)\), \(b\in[-4,4]\). Since AAPC samples \(x+b-f_0\), the exact correct
candidate is

\[
  b^\star=\epsilon,\qquad
  x+b^\star-f_0=x-d_{\rm GT}.
\]

A unit test with impulse features must establish channel order, sign, scale,
and boundary masks. These similarities are not presented as a posterior,
categorical logits, or SAV's final decision margin.

## Common Identifiability Mask

Candidate support first requires valid training disparity and all nine
right-view coordinates in bounds. For clean plus \(K\) sampled environments,
the common mask is the intersection of this geometric support and pixels whose
left-center luminance and luminance at all nine sampled right-candidate
locations remain in \([0.02,0.98]\) in every environment. At every clip and
scale, a sampled set is ineligible and resampled if the common mask contains
less than 70% of clean geometric support. These values are fixed for the first
pilot and may not be selected on confirmation or test EPE.

Using one common mask prevents an environment from appearing easy by
invalidating its hard pixels. The method makes no robustness claim for
occluded, out-of-bounds, or destructively clipped correspondences.

## Finite Empirical Robust Objective

For environment \(k\), use a margin-free multicandidate logistic ranking
surrogate

\[
  \ell_k(p)=
  \operatorname{softplus}\left(
    \log\sum_{b\ne b^\star}\exp e_k(p,b)
    -e_k(p,b^\star)
  \right).
\]

First reduce every coherent clip environment on the same common mask:

\[
  \bar\ell_k=\frac{1}{|\Omega|}
    \sum_{p\in\Omega}\ell_k(p).
\]

Then select one clip-level environment and use its exact loss:

\[
  k^\star=\operatorname{stopgrad}\arg\max_{k\le K}\bar\ell_k,
  \qquad
  \mathcal L_{\rm SCR}=\bar\ell_{k^\star}=\max_{k\le K}\bar\ell_k.
\]

If any negative candidate equals or exceeds the positive,
\(\ell_k(p)\ge\log2\). Defining \(R_k\) as candidate-misordering risk on the
same common mask gives the finite-set bound

\[
  \max_{k\le K}R_k
  \le \mathcal L_{\rm SCR}/\log2.
\]

Equivalently,
\(\sup_{q\in\Delta_K}\sum_kq_k\bar\ell_k=\max_k\bar\ell_k\), so the max is
empirical DRO over distributions supported on the \(K\) coherent clip
environments. There is no continuous-set guarantee. Projected adversarial
ascent and pixel-conditioned environment selection are excluded from the first
pilot.

## One Trainable Interface

Freeze all released SAV weights and insert one shared linear rank-8 residual
map before AAPC:

\[
  F'=(I+BA)F,\quad
  A\in\mathbb R^{8\times128},\quad
  B\in\mathbb R^{128\times8}.
\]

\(A\) is randomly initialized and \(B=0\), so the initial model is exactly
released SAV. The same map processes left/right features; fixed average pooling
provides coarser scales. At inference \(I+BA\) is materialized as one standalone
1x1 projection after feature concatenation.

The first backward pass must give nonzero finite \(\nabla B\); \(\nabla A=0\)
is expected until one \(B\) update, after which \(\nabla A\) must become
nonzero.

## Memory-Exact Training

For both SCR-DRO and its augmentation-only control:

1. sample the identical \(K\) coherent radiance trajectories;
2. score their mean candidate losses on the common mask without recurrent
   graphs;
3. stop-gradient select the worst clip index;
4. re-encode the selected clip with gradients;
5. run SAV recurrently only on the clean and selected-worst clips.

The augmentation-only control uses the identical adapter, worst-index rule,
clean/worst sequence losses, samples, steps, and optimizer. The sole difference
is \(\lambda_{\rm SCR}=0\).

The complete loss is

\[
  \mathcal L=
  \mathcal L_{\rm seq}^{clean}
  +\mathcal L_{\rm seq}^{worst}
  +\lambda_{\rm SCR}\mathcal L_{\rm SCR}.
\]

Train first on original SceneFlow video geometry, then continue the same adapter
on SCARED d1--7. No Middlebury resampling, teacher, new SCARED module, or output
loss is used in the pilot.

## Inference

Inference uses one released-SAV-derived video model plus one 128-channel 1x1
matching projection. No renderer, teacher, second stereo model, posterior
sampling, checkpoint ensemble, test-time optimization, or output correction is
present.

## Focused Contribution

The paper does not claim a new DRO theorem, physical renderer, LoRA algorithm,
or temporal architecture. The one mechanism is:

> empirical worst-environment ordering of exact local stereo candidate evidence
> under a surface-coupled uncertainty model that preserves geometry while
> permitting correct endoscopic cross-view radiance disagreement.

Its value beyond “augmentation + hard mining + ranking” is entirely
result-dependent and must be established by matched controls and
surface-coupling interventions.

## Decisive Validation

### Gate A: uncertainty-model validity

- Compare global jitter, image-plane fields, shared-view surface fields,
  full view-asymmetric surface coupling, and shuffled transport.
- Freeze parameters on d1--7 train only.
- Require improved match to held-train radiance statistics, exact label
  preservation, and common support above 70%.

### Gate B: one-clip mechanism

- Verify exact AAPC indices/sign/masks and zero initial output difference.
- Overfit one SceneFlow clip; evaluate held nuisance trajectories.
- Compare identical hard-environment augmentation with versus without
  \(\mathcal L_{\rm SCR}\).
- Pass only if SCR-DRO improves held worst-environment candidate rank and final
  recurrent EPE beyond augmentation-only.
- Log the matching-feature norms and singular values of \(I+BA\) as
  diagnostics, not loss terms, to distinguish better ordering from simple
  similarity-temperature inflation.

### Gate C: internal mechanism confirmation

- Fixed rank 8, fixed \(K\), fixed loss weight, two seeds.
- Endpoints: candidate misorder, EPE, Bad2, natural
  radiance-discrepancy-stratified EPE, and DTCE.
- Pass only if SCR-DRO beats augmentation-only by at least 3% relative EPE,
  improves Bad2, and loses most incremental gain under shuffled surface
  transport.

### Gate D: locked endoscopic evaluation

- Freeze the entire recipe before d8k4/d9k4 and unused DRENDS Seq03--14.
- Compare released SAV, equal-step full-core FT, equal-parameter adapter FT,
  augmentation-only, and the current single-model fallback.
- Report per-clip/aggregate EPE, Bad2, depth MAE/AbsRel, DTCE,
  motion-compensated temporal consistency, runtime, and parameters.
- Require improvement over ordinary FT and the single-model fallback without
  temporal regression, plus the same direction on locked DRENDS.

## Stop Rule

Reject the mechanism if Gate B fails. Do not add a renderer, normals, projected
ascent, larger adapter, teacher, extra temporal loss, or output filtering to
rescue it.

## Compute

- Data/statistics and unit gate: 4 A100s, 2--4 GPU-hours.
- One-clip gate: 1 A100, <3 GPU-hours.
- Two-seed pilot: 4 A100s, 20--40 GPU-hours.
- Conditional long training: 4 A100s, 60--120 GPU-hours.
