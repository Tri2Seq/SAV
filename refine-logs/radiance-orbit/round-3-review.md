# Round 3 Strict Review

<details>
<summary>Full raw reviewer response</summary>

## Verdict

**REVISE — overall 7.9/10.**

The proposal is now scientifically focused, dimensionally correct, fair in its intended control, and close to implementation-ready. The anchor is preserved, the AAPC interface is valid, and the finite-\(K\) risk bound is defensible.

However, one remaining objective/implementation mismatch is blocking:

- the written loss uses a **per-pixel environment maximum**;
- the two-pass implementation re-encodes only one **clip-level worst environment**.

Those are different objectives. The empirical-DRO equivalence is also incorrect for the currently written per-pixel maximum. After replacing the objective with a clip-level maximum of mean candidate loss, the proposal is ready for the falsification pilot.

It is not paper-evidence ready because no mechanism result exists yet.

## Anchor and Contribution Assessment

**Anchor preserved: yes. Drift: no.**

The proposal now contains one sharp contribution:

> empirical worst-environment adaptation of exact local correspondence evidence under a surface-coupled, view-asymmetric endoscopic radiance model.

The uncertainty construction, candidate loss, and low-rank metric are parts of that mechanism rather than independent modules. The scope is appropriately limited to robust correspondence adaptation inside frozen SAV.

## Feature-Dimension Verification

The revised \(128\)-channel dimension is correct.

Local code establishes:

- `DepthExtractor.conv`: 32 output channels;
- `fnet`: 96 output channels;
- matching feature:
  \[
  F=\operatorname{concat}(F_{\rm VDA}^{32},F_{\rm fnet}^{96})
  \in\mathbb R^{128};
  \]
- AAPC splits this into four 32-channel groups.

Therefore,

\[
A\in\mathbb R^{8\times128},\qquad
B\in\mathbb R^{128\times8},
\]

and \(I+BA\) is a \(128\times128\) projection. My previous 192-channel statement was incorrect.

## AAPC Interface and Sign Verification

The revised interface is valid.

For \(a=0\), wide AAPC compares

\[
F_L(x),\quad F_R(x+b-f_0).
\]

With

\[
f_0=d_{\rm GT}+\epsilon,
\]

the correct candidate satisfies

\[
x+b^\star-f_0=x-d_{\rm GT},
\]

hence

\[
b^\star=\epsilon.
\]

Channels 36–44 in each 81-channel group are exactly the \(a=0\), \(b\in[-4,4]\) entries. Averaging the four groups gives nine center-pixel candidate evidence similarities. They are correctly described as auxiliary similarities, not SAV logits or posteriors.

The impulse-feature unit test remains necessary because dataset disparity signs and scale conversions can still be mishandled when constructing \(d_{\rm GT}^s\), but the proposal’s equation is now correct.

## Risk-Bound Verification

For

\[
\ell_k(p)=
\operatorname{softplus}\left(
\log\sum_{b\ne b^\star}\exp e_k(p,b)
-e_k(p,b^\star)
\right),
\]

if any negative candidate satisfies \(e_k(p,b)\ge e_k(p,b^\star)\), then the softplus argument is nonnegative and

\[
\ell_k(p)\ge\log 2.
\]

Thus

\[
\mathbf1[\mathrm{misorder}_{k,p}]
\le \ell_k(p)/\log2
\]

is valid.

The common-mask-conditioned finite-\(K\) risk bound is also valid once \(R_k\) is explicitly defined over the same \(\Omega\).

## Remaining Blocking Objective Mismatch

The proposal defines

\[
\mathcal L_{\rm SCR}
=
\frac1{|\Omega|}
\sum_{p\in\Omega}\max_k\ell_k(p).
\]

This lets the adversary select a different environment for every pixel. But the implementation:

1. computes each environment’s mean loss;
2. selects one worst clip index;
3. re-encodes only that environment with gradients.

That implementation optimizes

\[
\max_k
\frac1{|\Omega|}
\sum_{p\in\Omega}\ell_k(p),
\]

not

\[
\frac1{|\Omega|}
\sum_p\max_k\ell_k(p).
\]

These quantities are not equal.

The current empirical-DRO equivalence is also false for the per-pixel maximum. A distribution over the \(K\) coherent clip environments gives

\[
\sup_{q\in\Delta_K}
\sum_k q_k\bar\ell_k
=
\max_k\bar\ell_k,
\]

where

\[
\bar\ell_k=
\frac1{|\Omega|}\sum_{p\in\Omega}\ell_k(p).
\]

It does not give the mean of per-pixel maxima unless the adversary may choose a conditional environment distribution \(q(k\mid p)\).

### Required correction

Use:

\[
\bar\ell_k=
\frac1{|\Omega|}\sum_{p\in\Omega}\ell_k(p),
\]

\[
k^\star=\operatorname{stopgrad}\arg\max_k\bar\ell_k,
\]

\[
\mathcal L_{\rm SCR}
=
\bar\ell_{k^\star}
=
\max_k\bar\ell_k.
\]

Then:

- the two-pass implementation is exact;
- the same selected environment runs recurrently;
- empirical DRO over distributions supported on the \(K\) clips is exact;
- the risk bound becomes
  \[
  \max_kR_k
  \le
  \mathcal L_{\rm SCR}/\log2.
  \]

Keeping the per-pixel maximum would require recomputing all \(K\) environments with gradients and defining a pixel-conditioned adversary. That is less simple and should be rejected for the pilot.

## Masking Verification

The common intersection mask and 70% eligibility rule solve the principal fairness problem:

- every environment is evaluated on the same pixels;
- an environment cannot lower its loss by invalidating difficult correspondences;
- destructive clipping is explicitly outside the robustness claim;
- the fixed threshold cannot be tuned on confirmation/test EPE.

One implementation detail should be explicit: the luminance validity test should cover the left center and the nine sampled right candidate locations, not merely the GT-corresponding right pixel. Otherwise clipped negative candidates can artificially simplify ranking.

The 70% requirement should be applied per clip and scale, or its aggregation rule should be predeclared.

## Fairness Verification

The augmentation-only comparison is fair in design:

- same adapter;
- same \(K\) environments;
- same common mask;
- same worst-index selection;
- same clean and worst sequence losses;
- same steps and optimizer;
- only \(\lambda_{\rm SCR}\) differs.

Because the adapter evolves differently, the two methods may eventually select different worst environments. That is acceptable: the selection algorithm and candidate sets are identical. If exact sample-path matching is desired for the first one-clip diagnostic, selection can temporarily use frozen released-SAV similarities, but this is not necessary for the main method.

## Adapter Verification

The linear interface is correct and minimal:

\[
F'=(I+BA)F.
\]

With random \(A\) and \(B=0\):

- initial \(F'=F\);
- initial SAV output is preserved;
- \(\nabla B\) may be nonzero on the first step;
- \(\nabla A=0\) initially;
- \(\nabla A\) becomes available after \(B\neq0\).

Materializing \(I+BA\) as one standalone \(128\)-channel \(1\times1\) projection is accurate.

## Remaining Non-Blocking False Wording

The loss is called “scale-free,” but it is not invariant to similarity scaling. Multiplying feature magnitudes scales the dot-product evidence and changes the softplus loss. It has no hand-chosen margin \(\gamma\), but it is still logit-scale sensitive.

Remove “scale-free” or replace it with “margin-free multicandidate logistic ranking surrogate.” Do not add another normalization module before the pilot. Log feature norms as a diagnostic so a positive result cannot be dismissed as simple correlation-temperature inflation.

## Novelty and Simplicity

The method is now simpler than Round 2:

- one uncertainty family;
- one exact evidence object;
- one finite empirical robust objective;
- one rank-8 linear matching metric;
- one selected adverse recurrent branch.

The distinction from AquaStereo, RobuStereo, and RoSe remains credible:

- no diffusion generator;
- no robust feature encoder replacement;
- no clean/adverse output distillation;
- correct cross-view radiance disagreement is permitted;
- supervision acts on local correspondence ordering.

The novelty is sufficient for a falsification pilot. Whether it is sufficient for a strong paper remains result-dependent, especially against the reviewer summary “structured augmentation plus hard mining plus logistic ranking.”

## Scores

| Dimension | Score | Assessment |
|---|---:|---|
| Problem Fidelity | 9.0 | Directly addresses the measured endoscopic failure while preserving the frozen SAV video prior. |
| Method Specificity | 7.5 | Interface, sign, dimensions, masks, and initialization are concrete; the written objective still conflicts with the two-pass algorithm. |
| Contribution Quality | 8.0 | One focused mechanism with an honest finite-sample risk interpretation; scientific value still requires evidence beyond augmentation. |
| Frontier Leverage | 8.0 | Cleanly positioned against the named recent stereo-robustness methods without copying their heavy components. |
| Feasibility | 6.5 | Nearly implementable, but the current per-pixel maximum cannot be optimized by re-encoding only one selected clip. |
| Validation Focus | 9.5 | Strong falsification gates, matched controls, locked evaluation, and an appropriate stop rule. |
| Venue Readiness | 6.0 | Proposal is close to pilot-ready but has no positive mechanism evidence and retains one objective inconsistency. |

Weighted overall: **7.9/10**.

## Required Fixes for Dimensions Below 7

### Feasibility — Priority: Critical

- **Weakness:** Per-pixel max requires gradients through potentially different environments at different pixels, while the implementation re-encodes only one clip.
- **Fix:** Change to max-over-environment of the common-mask mean loss. This aligns the objective, empirical-DRO interpretation, risk bound, stop-gradient selection, and memory plan.

### Venue Readiness — Priority: High

- **Weakness:** No pilot result yet shows that the auxiliary candidate objective improves frozen SAV’s final recurrent output.
- **Fix:** After correcting the objective, run Gate A and Gate B exactly as written. Do not expand the method before those gates pass.

## Simplification Opportunities

- Use the clip-level maximum; reject pixel-conditioned adversarial selection.
- Remove only the inaccurate “scale-free” adjective.
- Keep \(K\), rank, luminance bounds, and 70% support fixed for the pilot.
- Do not add feature normalization, norm penalties, projected ascent, or additional adapters before Gate B.

## Modernization Opportunities

- Log the singular values or norm of \(I+BA\), candidate-ranking accuracy, and feature norms as diagnostics, not optimization terms.
- State empirical DRO formally through \(\Delta_K\).
- Unit-test the feature-scale disparity conversion separately at \(1/4\), \(1/8\), and \(1/16\).

## Drift Warning

**No drift.**

The proposal continues to satisfy the original problem anchor and makes no inflated claim of new temporal architecture or physical rendering.

## Final Committee Verdict

- **Proposal ready for falsification pilot as written:** No.
- **Proposal ready after the clip-level objective correction and wording cleanup:** Yes.
- **Paper evidence ready:** No.

The remaining blocker is localized and does not require conceptual redesign. Once the loss is changed from mean-of-per-pixel-max to max-of-environment-mean, the proposal is coherent enough to implement and test.

**Status: REVISE once more, then proceed to Gate A/B.**

</details>
