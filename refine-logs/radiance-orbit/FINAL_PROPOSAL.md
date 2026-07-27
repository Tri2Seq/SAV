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

## Starting Evidence

- Released SAV scores 1.616 px EPE on the used d8--9 protocol; the current
  single-model adapted fallback is about 1.538 px.
- At correct SCARED correspondences, median/p90 left-right brightness
  discrepancy is 11.8%/45.8%, and 97.3% of log-ratio variance is spatially
  varying.
- Four stereo methods show the same monotonic error increase with discrepancy
  over 98.95M shared pixels.
- A smooth asymmetric radiance field during training gives a small positive
  SCARED/DRENDS direction, but generic invariant costs, candidate transport,
  feature normalization, and post-correlation adapters fail.

The closest literature already covers adverse stereo generation, clean/adverse
distillation, distribution sharpening, generative disparity ambiguity, and
generic LoRA. The remaining question is whether correct local correspondence
can remain ordered when the same wet surface point has bounded but unequal
left/right radiance.

## Hypothesis

Geometry determines the correct correspondence under a geometry-preserving
radiance intervention. It does not determine a learned similarity's ordering or
confidence.

> Under a statistically fitted, surface-coupled and view-asymmetric endoscopic
> radiance family, minimizing the worst sampled local candidate-misordering
> surrogate improves a frozen video stereo matcher beyond identical
> hard-radiance augmentation with disparity supervision alone.

The hypothesis is false if candidate ordering improves without final recurrent
EPE improvement, or if the incremental gain survives shuffled surface
transport.

## Surface-Coupled Radiance Environments

For each labeled SceneFlow or SCARED clip, define perturbations on the left
surface chart:

\[
\nu_t(p)=\{u_t(p),v^L_t(p),v^R_t(p),s^L_t(p),s^R_t(p),c_t\}.
\]

- \(u_t\): shared low-frequency diffuse/response field.
- \(v^L_t,v^R_t\): bounded view-specific illumination residuals.
- \(s^L_t,s^R_t\): sparse soft highlights on the same surface support, with
  different amplitudes and bounded view offsets.
- \(c_t\): monotone response/clipping coefficients.

Training disparity forward-warps surface variables to the right chart;
frontmost disparity resolves collisions. The label is unchanged, while
corresponding visible pixels may have different radiance. Coefficients follow
bounded AR(1) trajectories through a clip. This is a radiance-inspired
statistical uncertainty model, not a BRDF renderer or material-point temporal
transport model.

The finite strength orbit is fitted once from domain-wise SCARED d1--5
statistics: left/right log-ratio quantiles, post-global residual spectrum, and
spatial variance fraction. Strength is treated as a dataset-level latent
variable rather than collapsed to one pooled estimate. SCARED d6--7 is used
only for the internal held-statistics check. The construction must match it
better than global jitter and the existing image-plane log-gain field without
changing disparity or frame order.

## Exact Candidate-Evidence Interface

SAV concatenates 32 VDA and 96 convolutional matching channels:

\[
F\in\mathbb R^{128}.
\]

At each scale use one shared training anchor

\[
f_0=d_{\rm GT}+\epsilon,\qquad \epsilon\in\{-4,\ldots,4\}.
\]

In wide AAPC, retain center-left offset \(a=0\): channels 36--44 inside
each 81-channel feature group. Average four groups to obtain nine raw candidate
evidence similarities \(e_k(p,b)\), \(b\in[-4,4]\). Because AAPC samples
\(x+b-f_0\), the correct candidate is:

\[
b^\star=\epsilon,\qquad x+b^\star-f_0=x-d_{\rm GT}.
\]

These are auxiliary similarities, not categorical logits, a posterior, or
SAV's final decision margin.

## Common Support

The common mask across clean and all \(K\) environments requires:

- valid disparity;
- all nine right candidate coordinates in bounds;
- left-center luminance and all nine right-candidate luminances in
  \([0.02,0.98]\).

At every clip and scale, resample an environment set if common support is below
70% of clean geometric support. No claim is made for occluded, out-of-bounds,
or destructively clipped correspondences.

## Empirical Robust Objective

For environment \(k\):

\[
\ell_k(p)=
\operatorname{softplus}\left(
\log\sum_{b\ne b^\star}\exp e_k(p,b)-e_k(p,b^\star)
\right),
\]

\[
\bar\ell_k=|\Omega|^{-1}\sum_{p\in\Omega}\ell_k(p),
\qquad
k^\star=\operatorname{stopgrad}\arg\max_k\bar\ell_k,
\]

\[
\mathcal L_{\rm SCR}=\bar\ell_{k^\star}=\max_k\bar\ell_k.
\]

If a negative candidate outranks the positive, \(\ell_k(p)\ge\log2\). On the
finite sampled environments:

\[
\max_{k\le K}R_k\le\mathcal L_{\rm SCR}/\log2.
\]

This equals empirical DRO over distributions supported on the \(K\) coherent
clip environments. There is no continuous-set guarantee or pixel-conditioned
adversary.

## One Trainable Interface

Freeze released SAV and train one shared linear rank-8 residual matching map:

\[
F'=(I+BA)F,\quad
A\in\mathbb R^{8\times128},\quad
B\in\mathbb R^{128\times8}.
\]

\(A\) is random and \(B=0\), preserving released SAV exactly. The map processes
both views before AAPC; fixed pooling carries it to coarser scales. It contains
2,048 parameters and becomes one standalone 128-channel 1x1 projection at
inference.

## Exact Training and Fair Control

Both SCR-DRO and augmentation-only:

1. sample identical \(K\) coherent environments;
2. score their common-mask candidate losses without recurrent graphs;
3. stop-gradient select the worst clip;
4. re-encode it with gradients;
5. run SAV recurrently only on clean and selected-worst clips.

The total loss is:

\[
\mathcal L=
\mathcal L_{\rm seq}^{clean}
+\mathcal L_{\rm seq}^{worst}
+\lambda_{\rm SCR}\mathcal L_{\rm SCR}.
\]

The augmentation control is identical except
\(\lambda_{\rm SCR}=0\). Train first on original SceneFlow videos and continue
the same adapter on SCARED d1--7. No teacher, Middlebury pseudo-video, new
temporal module, or output loss is used.

## Inference

Inference uses one SAV-derived video model plus one 1x1 matching projection.
There is no renderer, teacher, second stereo model, posterior sampling,
checkpoint ensemble, test-time optimization, or output correction.

## Contribution Boundary

The contribution is:

> clip-level empirical robust optimization of exact local candidate evidence
> under surface-coupled, view-asymmetric endoscopic radiance environments.

It is not claimed as a new DRO theorem, physical renderer, LoRA algorithm, or
temporal architecture. Its value beyond structured augmentation, hard mining,
and logistic ranking must be earned empirically.

## Falsification Gates

1. **Environment validity:** the surface-coupled family must best match held
   d1--7 radiance statistics while preserving geometry.
2. **One-clip mechanism:** SCR-DRO must improve held-environment candidate rank
   and final recurrent EPE beyond identical augmentation-only training.
3. **Internal confirmation:** two seeds; at least 3% relative EPE gain over
   augmentation-only, improved Bad2, and loss of incremental gain under
   shuffled transport.
4. **Locked evaluation:** freeze the recipe before d8k4/d9k4 and unused DRENDS
   Seq03--14; beat ordinary FT and the current single-model fallback without
   temporal regression.

Reject at Gate 2 if it fails. Do not rescue it with a generator, larger adapter,
teacher, extra temporal loss, or output filtering.
