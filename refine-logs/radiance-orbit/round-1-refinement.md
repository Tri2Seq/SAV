# Round 1 Refinement

## Problem Anchor

Estimate accurate and temporally stable metric depth from stereo endoscopic
video. Use SCARED datasets 1--7 for training and datasets 8--9 for testing
following the EndoDAV split, with DRENDS as the secondary transfer benchmark.
Start from the released Stereo Any Video checkpoint and preserve its natural
video prior. The required advance is a mechanism that beats both released SAV
and equal-budget long SCARED fine-tuning; it may not rely on a test-time teacher,
checkpoint ensemble, oracle gauge, or output filter.

## Anchor Check

- Original bottleneck: ordinary fine-tuning gives a positive but small
  endoscopic gain; correct correspondences undergo large spatially varying,
  view-asymmetric radiance changes that all tested matchers find difficult.
- Why the revised method still addresses it: the revision acts directly on
  correct-versus-competing stereo evidence under a physically bounded
  endoscopic radiance set while preserving SAV's released video prior.
- Reviewer suggestions rejected as drift: no second temporal module, flow
  network, diffusion renderer, posterior generator, test-time teacher, or
  output filter is added. The contribution is explicitly narrowed to robust
  correspondence adaptation inside a frozen video-stereo model.

## Simplicity Check

- Dominant contribution: worst-environment ordering of exact center-pixel
  stereo candidate similarities under a surface-coupled, view-asymmetric
  radiance uncertainty set.
- Components removed or merged: two-branch equality consistency, 17-bin
  pseudo-candidates, tangent/orbit terminology, categorical-logit language,
  nonlinear adapter, feature distillation, and three recurrent branches.
- Suggestions rejected as unnecessary complexity: projected adversarial ascent
  is deferred until sampled worst-of-K establishes a signal; one small sampled
  set is the minimal pilot.
- Smallest adequate route: one mergeable linear rank-8 matching adapter; one
  clean trajectory and one selected worst-radiance trajectory; no auxiliary
  prediction head.

## Changes Made

### 1. Corrected the AAPC interface

- Reviewer said: grouping all offset pairs by \(b-a\) mixes neighboring left
  pixels and is not a center-pixel candidate volume.
- Action: retain \(a=0\) only and use the nine existing \(b\in[-4,4]\)
  similarities, averaged over four feature groups. Evaluate every nuisance
  sample at one shared GT-jittered flow anchor.
- Reasoning: this removes the local-constant-disparity assumption and makes the
  positive candidate exact under the sampler convention.
- Impact: the object is now correctly named candidate evidence similarity, not
  a logit or SAV decision margin.

### 2. Replaced unsupported equality with robust ordering

- Reviewer said: fixed geometry does not imply equal confidence under clipping
  or specularity.
- Action: optimize the worst sampled environment's correct-candidate ranking,
  not equality of margin magnitude.
- Reasoning: geometry fixes the correct ordering when the sample remains
  identifiable, while confidence may legitimately change.
- Impact: the loss has a direct risk-bound interpretation and cannot minimize
  merely by making all feature norms small.

### 3. Made the uncertainty set surface-coupled

- Reviewer said: independent image-plane fields are not a physical
  geometry-preserving intervention.
- Action: create shared diffuse and view-specific specular variables in the
  left surface chart, transport them to the right view with training disparity
  and a frontmost z-buffer, and mask occluded/saturated/non-identifiable pixels.
- Reasoning: both views now modify the same surface point without enforcing
  brightness constancy.
- Impact: the novelty resides in the endoscopic uncertainty set and its
  stereo-candidate consequence, not generic augmentation.

### 4. Corrected the adapter and video claims

- Reviewer said: the nonlinear bottleneck is not mergeable LoRA, and the
  contribution was frame-local.
- Action: use the linear map \(F'=(I+BA)F\), with rank 8 and zero-initialized
  \(B\). Fuse \(I+BA\) into one 1x1 projection at inference. Define each
  nuisance environment as a coherent parameter trajectory over the entire SAV
  clip and select the worst clip-level ranking risk.
- Reasoning: one linear interface is enough to change AAPC evidence at all
  scales. SAV's recurrent temporal computation remains frozen and processes
  the same coherent environment trajectory.
- Impact: no separate temporal module is claimed; the contribution is robust
  adaptation of a video-stereo matcher.

## Revised Proposal

# Research Proposal: SCR-DRO

## Title

**Surface-Coupled Radiance DRO for Endoscopic Stereo Video**

## Problem Anchor

Estimate accurate and temporally stable metric depth from stereo endoscopic
video. Use SCARED datasets 1--7 for training and datasets 8--9 for testing
following the EndoDAV split, with DRENDS as the secondary transfer benchmark.
Start from the released Stereo Any Video checkpoint and preserve its natural
video prior. The required advance is a mechanism that beats both released SAV
and equal-budget long SCARED fine-tuning; it may not rely on a test-time teacher,
checkpoint ensemble, oracle gauge, or output filter.

## Evidence and Boundary

Released SAV scores 1.616 px EPE on the used d8--9 protocol. The current
single-model adapted fallback is about 1.538 px. At correct SCARED
correspondences, median/p90 left-right brightness discrepancy is 11.8%/45.8%,
and 97.3% of its log-ratio variance is spatially varying. Across 98.95M shared
pixels, four stereo models all show strongly increasing error with this
discrepancy. A smooth asymmetric radiance field used during short SCARED
training gives a small positive SCARED and DRENDS result, but generic
candidate-cost corrections and correlation adapters fail.

Recent work closes several easy novelty claims. AquaStereo
(<https://arxiv.org/abs/2607.04303>) and RobuSTereo
(<https://arxiv.org/abs/2507.01653>) generate geometry-consistent adverse
stereo data. RoSe (<https://arxiv.org/abs/2509.19165>) trains clean/adverse
pairs with the same disparity and distills scene outputs. CMD
(<https://arxiv.org/abs/2504.21302>) constrains multimodal target
distributions, and StereoFlow (<https://arxiv.org/abs/2607.19986>) introduces
generative static-stereo ambiguity modeling. Therefore synthetic appearance,
clean/adverse consistency, LoRA, or multimodality alone are not contributions.

The unresolved physical difference is that endoscopic left/right observations
of the same wet surface point may correctly remain radiometrically different.
The method must preserve *candidate ordering under bounded, surface-coupled
view-asymmetric radiance*, not make images, features, outputs, or confidence
magnitudes equal.

## Hypothesis

For surface geometry \(G\), disparity \(d(G)\), and an admissible endoscopic
radiance trajectory \(\nu\), the renderer changes appearance but not geometry:

\[
  d(R(G,\nu))=d(G).
\]

For pixels that remain visible and identifiable, this implies that the correct
candidate should outrank local alternatives. It does not imply invariant
feature values or invariant confidence. The falsifiable hypothesis is:

> A video matcher adapted to minimize worst-environment local
> candidate-misordering risk under a surface-coupled endoscopic radiance set
> will generalize better than the same matcher trained with the identical
> interventions and disparity loss alone.

## One Mechanism

The proposed method is **Surface-Coupled Radiance Distributionally Robust
Optimization (SCR-DRO)**.

### Surface-coupled uncertainty set

For every labeled SceneFlow or SCARED training clip, use the left surface chart
and disparity to define a radiance state:

\[
  \nu_t(p)=\{u_t(p),v^L_t(p),v^R_t(p),s^L_t(p),s^R_t(p),c_t\}.
\]

- \(u_t\) is a shared low-frequency diffuse/response field.
- \(v^L_t,v^R_t\) are bounded view-specific illumination residuals.
- \(s^L_t,s^R_t\) are sparse soft specular lobes coupled to the same surface
  support but allowed different amplitude and small view-dependent displacement.
- \(c_t\) is a monotone response/clipping parameter.

All variables are created on the left surface chart. They are forward-warped to
the right chart with training disparity, resolving collisions by frontmost
disparity. Thus corresponding visible pixels share a physical surface state
without being forced to share intensity. Parameter knots follow a bounded AR(1)
trajectory over the whole video clip; the selected environment is therefore a
coherent video corruption, not independent frame jitter.

Bounds are fitted once on SCARED d1--7 training correspondences using
predeclared statistics: left/right absolute log-ratio quantiles, post-global
spatial residual spectrum, saturation rate, specular area/size, and temporal
autocorrelation. Pixels made saturated, occluded, out of bounds, or below a
minimum local contrast are marked non-identifiable and excluded from candidate
ranking supervision.

The uncertainty set passes its own data gate only if it matches held d1--7
statistics better than global color jitter and the existing image-plane
log-gain field, without modifying disparity or temporal ordering.

### Exact nine-candidate similarity

At scale \(s\), form one shared training-only anchor

\[
  f_0^s(p)=d_{\rm GT}^s(p)+\epsilon,\qquad
  \epsilon\sim\{-4,\ldots,4\}.
\]

The sign and scale convention are unit-tested against AAPC's sampler. For every
radiance environment, evaluate frozen SAV matching features at the same
\(f_0^s\). In AAPC's wide \(9\times9\) correlation layout, retain center-left
offset \(a=0\), channels 36--44 in each 81-channel feature group, and average
the four groups. This gives nine raw candidate evidence similarities
\(e_\nu^s(p,b)\), \(b\in[-4,4]\). The known correct candidate is
\(b^\star=\epsilon\), because AAPC samples the candidate at
\(x+b-f_0=x-d_{\rm GT}\). Validity requires an in-bounds right coordinate and an
identifiable surface point.

This auxiliary object is not called a posterior, logit, or SAV decision margin.
It directly supervises the matching representation that AAPC later feeds to
the frozen correlation MLP.

### Worst-environment ordering

Sample \(K\) admissible coherent radiance trajectories for the same geometry.
For environment \(k\), define:

\[
  \ell_k =
  \left[
    \gamma-e_k(b^\star)
    +\tau\log\sum_{b\ne b^\star}\exp(e_k(b)/\tau)
  \right]_+.
\]

The robust candidate loss is the worst valid environment,

\[
  \mathcal L_{\rm SCR}=\max_{k=1,\ldots,K}\ell_k.
\]

For any identifiable candidate set, if the correct candidate is misordered,
\(\ell_k\ge\gamma\) when the log-sum-exp is replaced by or upper-bounds the
maximum negative. Therefore:

\[
  \mathbf 1[\text{misorder in environment }k]
  \le \ell_k/\gamma,\qquad
  \sup_k R_{\rm misorder}
  \le \mathbb E[\max_k\ell_k]/\gamma.
\]

The proposition is deliberately limited: it bounds local candidate
misordering over the fitted admissible set, not final end-to-end EPE over all
possible lighting.

### One parameter-efficient interface

Freeze released SAV, including VDA, feature/context encoders, correlation MLP,
and recurrent update. Apply one shared linear rank-8 residual map to the
concatenated matching feature:

\[
  F'=(I+BA)F,
\]

where \(B\) is zero-initialized. The same map processes left and right base
features; fixed average pooling supplies coarser scales. Initial output is
exactly released SAV. At inference, \(I+BA\) is one fused 1x1 projection.

The adapter is trained by:

\[
  \mathcal L =
  \mathcal L_{\rm seq}^{clean}
  +\mathcal L_{\rm seq}^{worst}
  +\lambda_{\rm SCR}\mathcal L_{\rm SCR}.
\]

To bound memory, candidate losses select the worst of \(K\) encoded nuisance
trajectories, but only the clean and selected worst trajectory run through
SAV's recurrent refinement. Alternating clean/worst recurrent steps is allowed
if a paired batch exceeds memory.

Training first uses exact SceneFlow geometry with its original temporal
sequences, then continues the same adapter on SCARED d1--7. Middlebury defines
only a predeclared disparity-sampling target; it is not duplicated into fake
video. No new component is introduced in the SCARED stage.

### Inference

Inference uses one SAV-derived video model and one fused 1x1 matching
projection. There is no renderer, teacher, second stereo model, posterior
sampling, checkpoint ensemble, test-time optimization, or output correction.

## Focused Novelty Claim

SCR-DRO is not claimed as a new DRO theory, renderer, LoRA method, or temporal
architecture. Its single contribution is the combination that the physical
problem requires:

1. a surface-coordinate uncertainty set that preserves stereo geometry while
   allowing correct endoscopic cross-view radiance disagreement; and
2. worst-environment supervision of the exact center-pixel candidate evidence
   used by a frozen video stereo matcher.

AquaStereo/RobuSTereo enforce generated binocular structure and train on
adverse outputs; RoSe distills clean/adverse scene results. SCR-DRO neither
forces radiometric consistency nor matches clean outputs. It asks only whether
the correct local correspondence remains ordered in the worst bounded
view-asymmetric surface realization.

## Claim-Driven Validation

### Claim 1: the physical uncertainty set creates the intended problem

- Compare global jitter, independent image-plane fields, shared-view
  surface fields, and the full surface-coupled view-asymmetric set.
- Freeze ranges before model training.
- Measure held d1--7 log-ratio quantiles/spectrum, saturation/specular
  statistics, temporal autocorrelation, and exact disparity preservation.
- Gate: the full set must be the closest admissible model of held train
  statistics and must not change geometry.

### Claim 2: worst-environment ordering adds value beyond augmentation

- Exact matched comparison: same adapter, samples, steps, and interventions,
  with versus without \(\mathcal L_{\rm SCR}\).
- Necessary controls: mean candidate ranking instead of max; output disparity
  consistency; shared-view-only radiance; shuffled surface transport; ordinary
  long full-core FT.
- Development endpoints: held-environment worst-group candidate rank, EPE,
  Bad2, and natural high-discrepancy EPE on d1--7 confirmation.
- Gate: SCR-DRO beats augmentation-only by at least 3% relative EPE, improves
  Bad2 and worst-group candidate rank, and loses the incremental advantage when
  surface coupling is shuffled.

### Claim 3: one deployable model improves endoscopic stereo video

- Lock renderer ranges, adapter rank, weights, training steps, and checkpoint
  selection before opening d8k4/d9k4 and unused DRENDS Seq03--14.
- Compare released SAV, equal-step full-core FT, equal-parameter adapter FT,
  augmentation-only adapter, and the current single-model fallback.
- Report per-clip and aggregate EPE, Bad2, metric depth MAE/AbsRel, DTCE,
  motion-compensated temporal consistency, runtime, and parameters.
- Gate: beat ordinary FT and the single-model fallback spatially without
  temporal regression; preserve improvement direction on locked DRENDS; report
  paired hierarchical bootstrap intervals without treating seeds as new
  scenes.

## Highest-Risk Assumptions

1. A surface-coupled analytic uncertainty set can approximate the relevant
   endoscopic radiance variations without a renderer or normals.
2. Correcting nine-way local evidence is sufficient to change final recurrent
   disparity under a frozen SAV update.
3. The remaining error after strong ordinary FT is enriched in the natural
   discrepancy strata targeted by the uncertainty set.

## First Falsification Gate

Before long training, run a one-clip gradient and overfit test:

1. verify exact AAPC channel indices, sign, correct candidate, and masks;
2. verify zero-initialized adapter changes neither candidate similarities nor
   final SAV output;
3. verify \(\mathcal L_{\rm SCR}\) sends nonzero finite gradients to both
   low-rank factors after the required asymmetric initialization;
4. compare augmentation-only versus SCR-DRO on held nuisance trajectories.

Proceed only if SCR-DRO improves held worst-environment candidate rank and
end-to-end EPE beyond augmentation-only. Do not rescue failure with a larger
adapter, diffusion generator, teacher, or output filter.

## Compute

- Renderer/statistics gate: 4 A100s, 2--4 GPU-hours.
- Interface and one-clip overfit: 1 A100, <3 GPU-hours.
- Two-seed matched pilot: 4 A100s, 20--40 GPU-hours.
- Conditional long SceneFlow/SCARED stage: 4 A100s, 60--120 GPU-hours.
- Locked evaluation: 10--20 GPU-hours.
