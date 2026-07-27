# Round 2 Strict Review

<details>
<summary>Full raw reviewer response</summary>

## Verdict

**REVISE — overall 7.4/10. Not READY.**

This is a substantial improvement. The Problem Anchor is preserved, the method is markedly simpler, and there is now one recognizable mechanism:

> robust local correspondence ordering under a surface-coupled, view-asymmetric endoscopic radiance uncertainty set.

The revised route is implementable and distinct enough from AquaStereo, RobuStereo, and RoSe to justify a serious pilot. It is not yet READY because one candidate-sign statement is technically inconsistent, the finite-\(K\) objective is currently called stronger DRO than it actually is, and several implementation-level reductions remain underspecified.

## Anchor and Drift Assessment

**Anchor preserved: yes. Drift: no.**

The anchor is verbatim preserved. The proposal correctly narrows the new scientific claim to correspondence robustness inside a frozen SAV video prior. It no longer pretends to introduce a new video architecture. Coherent clip-level nuisance trajectories make the training intervention compatible with the video setting without adding an ornamental temporal module.

This is an appropriate scope decision.

## Resolution of Round-1 Blocking Objections

| Round-1 objection | Round-2 status |
|---|---|
| False 17-candidate interface | Resolved conceptually: \(a=0\), nine candidates |
| Different branch coordinate systems | Resolved: one shared training anchor |
| Raw correlations called logits/margins | Resolved: candidate evidence similarities |
| Unsupported equality of margin magnitudes | Resolved: correct-candidate ordering |
| False orbit/tangent terminology | Resolved |
| Independent image-plane perturbations | Substantially resolved by cross-view surface-chart transport |
| Nonlinear adapter called mergeable LoRA | Resolved with a linear low-rank map |
| Three recurrent branches | Resolved: clean plus selected worst branch |
| Frame-local method overclaiming video novelty | Resolved by narrowed claim and coherent clip environments |

## Remaining Blocking Technical Error

Given AAPC’s sampler,

\[
R(p-f_0),
\]

the \(a=0,b\) channel compares

\[
F_L(p)\quad\text{with}\quad F_R(p+b-f_0).
\]

If the correct sampler flow is \(f^\star\), the correct right coordinate is \(p-f^\star\). Therefore,

\[
p+b-f_0=p-f^\star
\quad\Longrightarrow\quad
b=f_0-f^\star.
\]

Consequently, if

\[
f_0=f^\star+\epsilon,
\]

then the correct candidate is

\[
b^\star=\epsilon,
\]

not \(-\epsilon\).

The proposal must either change \(b^\star\) to \(+\epsilon\), or define \(f_0=f^\star-\epsilon\). Dataset disparity sign conventions do not remove this algebraic inconsistency if \(f_0\) and \(f^\star\) are expressed in AAPC’s sampler convention.

The channel indexing itself is correct: center-left \(a=0\) corresponds to channels 36–44 within each 81-channel group.

## Theoretical Assessment

The ordering loss is now scientifically better founded:

\[
\ell_k=
\left[
\gamma-e_k(b^\star)
+\tau\log\sum_{b\ne b^\star}\exp(e_k(b)/\tau)
\right]_+.
\]

If a negative candidate equals or exceeds the positive, the log-sum-exp upper-bounds that negative and \(\ell_k\ge\gamma\). Therefore,

\[
\mathbf 1[\text{misorder}_k]\le\ell_k/\gamma
\]

is valid.

However, the stated guarantee only covers the **finite sampled set** \(k=1,\dots,K\). It does not bound the supremum over the continuous fitted radiance uncertainty set. Specifically,

\[
\sup_{k\le K}R_k
\le
\mathbb E[\max_{k\le K}\ell_k]/\gamma
\]

is defensible, but replacing the finite \(k\) with all \(\nu\in\mathcal N_{\rm endo}\) is not justified without adversarial optimization, a coverage argument, or an \(\epsilon\)-net/Lipschitz bound.

There are two honest options:

1. Call this **sampled worst-environment robust optimization**, not full-set DRO.
2. Define the empirical ambiguity set \(\mathcal Q_K\) as all distributions supported on the sampled environments. Then
   \[
   \sup_{q\in\mathcal Q_K}\mathbb E_q[\ell]=\max_{k\le K}\ell_k,
   \]
   and call it empirical DRO explicitly.

The latter preserves the SCR-DRO name without overstating continuous-set robustness.

Also revise this sentence:

> “Geometry fixes the correct ordering when the sample remains identifiable.”

Geometry fixes the correct correspondence, not the ordering produced by a learned similarity. Correct ordering is the desired robust decision condition being trained.

## Method Specificity Issues Still Requiring Definition

### Valid-mask reduction

Different radiance environments can produce different identifiable masks. If each \(\ell_k\) is averaged over its own mask, an environment can appear easy merely because it invalidated its difficult pixels.

Use a predeclared reduction such as:

- candidate loss: per-pixel maximum over environments in which that pixel is identifiable, followed by averaging;
- recurrent worst-branch selection: clip-level loss over a common support mask, or enforce a minimum valid-fraction gate before an environment is eligible.

Mask thresholds must be frozen before confirmation evaluation.

### Worst-environment selection

The selected environment index should be treated as a non-differentiable argmax with a valid subgradient through the selected branch. A memory-efficient implementation is:

1. score \(K\) environments without retaining recurrent graphs;
2. select the worst index;
3. re-encode that environment with gradients;
4. run only it and the clean clip recurrently.

State whether the augmentation-only control uses the identical worst-environment selection rule. It must, otherwise SCR-DRO benefits from harder sample selection as well as its candidate loss.

### Adapter initialization

With \(B=0\) and nonzero random \(A\):

- the first backward pass gives a gradient to \(B\);
- the gradient to \(A\) is exactly zero until \(B\) changes.

Therefore the falsification gate should expect nonzero \(\nabla B\) at initialization and nonzero \(\nabla A\) only after at least one \(B\) update. Requiring both on the first pass would be a false test failure.

### Inference fusion wording

\(I+BA\) can be materialized as one standalone \(1\times1\) projection. It cannot obviously be absorbed into either existing feature encoder because it acts after concatenating VDA and convolutional features. “One fused projection” is accurate; “merged into the frozen encoder” would not be.

## Novelty Assessment

### Versus AquaStereo

The distinction is now meaningful. AquaStereo uses depth-conditioned diffusion, teacher-guided disparity supervision, clean-branch scale preservation, and additional perception features. SCR-DRO instead models admissible cross-view disagreement and trains worst-case local candidate ordering without teacher outputs or radiometric equality.

### Versus RobuStereo

RobuStereo generates structurally aligned adverse-weather stereo data and introduces a specialized robust feature encoder. SCR-DRO’s uncertainty set explicitly permits view-dependent radiance disagreement at corresponding surface points and adapts one metric interface through candidate-order risk.

### Versus RoSe

RoSe learns from clean/adverse pairs through scene-level correspondence supervision and adverse-weather distillation. SCR-DRO does not align clean/adverse outputs; it imposes only correct local ordering in the worst sampled surface-coupled environment.

### Remaining novelty risk

A skeptical reviewer can still summarize SCR-DRO as:

> physically inspired stereo augmentation plus hard-environment mining plus a triplet-style ranking loss.

Therefore novelty is **plausible but result-dependent**. The decisive evidence is already correctly specified: the full method must beat identical augmentation-only training, and its incremental advantage must disappear when surface transport is shuffled or changed to shared-view corruption.

The “surface-coupled” claim should remain modest. Without normals, calibrated tip-light geometry, or a BRDF, this is a statistically fitted radiance uncertainty model, not a full physical endoscopic renderer.

## Implementability

**Implementable after the sign and reduction fixes.**

The core interface is compact:

- intercept concatenated matching features before AAPC;
- apply one shared \(192\times192\) linear metric represented by rank-8 factors;
- use the existing wide AAPC channels 36–44 from each feature group;
- evaluate the auxiliary evidence at one shared GT-jittered anchor;
- select one worst coherent trajectory;
- run the frozen recurrent SAV path for clean and selected-worst clips.

No new inference model, prediction head, or output operation is required.

The principal implementation risk is not architecture. It is building a surface-chart intervention that is sufficiently realistic without silently using inconsistent masks or geometry.

## Scores

| Dimension | Score | Assessment |
|---|---:|---|
| Problem Fidelity | 8.5 | Anchor preserved; mechanism directly targets the measured endoscopic correspondence failure while retaining SAV’s video prior. |
| Method Specificity | 6.5 | Much improved, but the written candidate sign is wrong and mask/worst-selection reductions need exact definitions. |
| Contribution Quality | 7.5 | One coherent mechanism with a limited risk interpretation; stronger than augmentation/KD, though still vulnerable to a hard-mining interpretation. |
| Frontier Leverage | 7.5 | Uses SAV appropriately and is technically distinct from AquaStereo, RobuStereo, RoSe, CMD, and StereoFlow. |
| Feasibility | 7.5 | Compact trainable interface and bounded compute; analytic surface-radiance construction remains the largest risk. |
| Validation Focus | 9.0 | Excellent matched controls, locked splits, mechanism gates, and refusal to rescue a failed hypothesis with more modules. |
| Venue Readiness | 6.0 | Credible proposal, but no positive mechanism result yet and two claims still require correction. |

Weighted overall: **7.4/10**.

## Required Fixes for Dimensions Below 7

### Method Specificity — Priority: Critical

- **Weakness:** \(b^\star=-\epsilon\) conflicts with the sampler equation; environment-specific mask averaging and argmax selection are underspecified.
- **Fix:** Correct the candidate sign, define a common/eligible mask reduction, specify stop-gradient worst-index selection, and give augmentation-only the same sample-selection process.

### Venue Readiness — Priority: High

- **Weakness:** Full-set DRO and physical-renderer language exceed what sampled analytic perturbations presently support; no pilot yet proves that the auxiliary nine-way evidence controls final recurrent disparity.
- **Fix:** State an empirical finite-\(K\) guarantee, call the renderer surface-coupled/radiance-inspired, and pass the existing one-clip mechanism gate before making venue-level claims.

## Simplification Opportunities

- Remove the unexplained Middlebury “disparity-sampling target” sentence unless a precise, necessary role is established. It does not support the dominant mechanism.
- Use sampled worst-of-\(K\) for the pilot; do not add projected ascent until sampling is shown to be the limiting factor.
- Keep one adapter rank and one fixed candidate temperature for the first mechanism test.
- Do not introduce feature consistency, output consistency, or another temporal loss into the method.

## Modernization Opportunities

- Define the empirical ambiguity set explicitly, making the max-over-\(K\) objective mathematically honest DRO.
- If the sampled pilot is positive, adversarially optimize only the low-dimensional radiance coefficients—not pixels—to approach continuous-set robustness without a generator.
- For temporal coherence, distinguish AR(1) parameter coherence from material-point transport. Do not claim the latter unless optical flow or 3D motion transports the chart between frames.

## Drift Warning

**No drift.**

The contribution is now properly scoped as robust endoscopic correspondence adaptation within a frozen video model. Temporal accuracy remains part of the acceptance criterion; a new temporal architecture is not falsely claimed.

## Final Committee Verdict

The revision converts CROM from a pseudo-formal consistency recipe into a credible, focused research mechanism. The exact nine-candidate interface, surface-coupled uncertainty set, and worst-environment ordering form a coherent pilot.

It is simpler, implementable, and meaningfully differentiated from the named frontier methods. It is not READY because the candidate sign is wrong as written, finite sampled robustness is overstated as full-set DRO, and no result yet shows that improving the auxiliary evidence changes SAV’s final disparity.

**Status: REVISE, then run the first falsification gate.**

</details>
