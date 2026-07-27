# Round 4 Strict Review

<details>
<summary>Full raw reviewer response</summary>

## Verdict

**READY for the falsification pilot — overall 9.1/10.**

The proposal now has:

- a preserved Problem Anchor;
- one focused mechanism;
- correct AAPC candidate geometry;
- correct 128-channel implementation;
- a mathematically consistent finite empirical-DRO objective;
- exact alignment between the objective and two-pass training;
- a fair augmentation-only control;
- explicit falsification and stop gates;
- no unnecessary prediction-time machinery.

There is no remaining blocking method issue.

This verdict means **ready to run Gate A/B**. It does not mean the paper, thesis claim, or positive-result evidence is ready.

## Equation Verification

For every coherent environment \(k\),

\[
\bar\ell_k
=
\frac1{|\Omega|}
\sum_{p\in\Omega}\ell_k(p),
\]

\[
k^\star
=
\operatorname{stopgrad}\arg\max_{k\le K}\bar\ell_k,
\]

\[
\mathcal L_{\rm SCR}
=
\bar\ell_{k^\star}
=
\max_{k\le K}\bar\ell_k.
\]

This exactly matches the two-pass implementation:

1. score all \(K\) environments;
2. select one coherent worst clip;
3. re-encode that clip with gradients;
4. use the same clip for candidate and recurrent losses.

The empirical-DRO identity is correct:

\[
\sup_{q\in\Delta_K}
\sum_k q_k\bar\ell_k
=
\max_k\bar\ell_k.
\]

For every \(k\),

\[
R_k\le \bar\ell_k/\log2,
\]

so

\[
\max_kR_k
\le
\mathcal L_{\rm SCR}/\log2.
\]

No continuous uncertainty-set guarantee or pixel-conditioned adversary is implied.

## AAPC Interface Verification

The candidate interface is correct:

- wide AAPC contains four \(9\times9\) pair groups;
- \(a=0\) is row 4;
- channels 36–44 in each 81-channel group represent \(b\in[-4,4]\);
- averaging those entries across four groups gives nine center-left candidate similarities;
- with \(f_0=d_{\rm GT}+\epsilon\), the correct candidate is \(b^\star=\epsilon\).

The impulse test verifies the implemented sign and channel mapping.

The reader must only be called on wide horizontal AAPC tensors. This is already part of the proposal and is not a blocking concern.

## Feature and Adapter Verification

The feature dimension is definitively \(128\):

\[
32\ \text{VDA channels}
+
96\ \text{fnet channels}
=
128.
\]

The adapter is:

\[
F'=(I+BA)F,
\qquad
A\in\mathbb R^{8\times128},
\quad
B\in\mathbb R^{128\times8}.
\]

Parameter count:

\[
8\cdot128+128\cdot8=2048.
\]

The code inserts it after VDA/fnet concatenation and before AAPC and multiscale pooling, which is exactly the intended location.

I independently reproduced the full SAV identity test with the released checkpoint:

- output shape: `(2, 1, 1, 224, 224)`;
- maximum absolute output difference after enabling the zero-initialized adapter: **0.0**;
- trainable adapter parameters: **2,048**.

All five lightweight tests also pass when executed manually in the LAS environment:

- exact adapter identity;
- factorized/materialized projection equality;
- center-candidate channel extraction;
- initial \(B/A\) gradient behavior;
- AAPC candidate-sign test.

## Masking Verification

The common mask is now properly defined over:

- valid disparity;
- all nine in-bounds right candidate coordinates;
- left-center luminance;
- luminance at all nine right candidate locations;
- clean and every sampled environment.

The 70% eligibility gate is applied per clip and scale. This prevents:

- invalid negative candidates from making ranking artificially easy;
- severe environments from winning by deleting difficult pixels;
- mask coverage at one scale from concealing failure at another.

The no-claim boundary for occluded or destructively clipped pixels is appropriate.

## Fairness Verification

The augmentation-only control is genuinely matched:

- identical sampled environments;
- identical common mask;
- identical adapter;
- identical worst-clip rule;
- identical clean/worst sequence supervision;
- identical optimizer, steps, and data;
- only \(\lambda_{\rm SCR}\) changes.

Thus a positive difference isolates candidate-order supervision rather than harder data selection, extra parameters, or additional recurrent computation.

## Scientific Contribution Assessment

The proposal now has one sharp contribution:

> clip-level empirical robust optimization of exact local candidate evidence under surface-coupled, view-asymmetric endoscopic radiance environments.

This is more than simply attaching LoRA to SAV, while remaining substantially simpler than adding a diffusion renderer, teacher, posterior model, or temporal architecture.

The novelty boundary is honest:

- not a new DRO theorem;
- not a physical BRDF renderer;
- not a new LoRA algorithm;
- not a new temporal architecture;
- not yet proven superior to augmentation and hard mining.

The matched control and shuffled-transport falsifier are exactly what must establish the last distinction.

## Scores

| Dimension | Score | Assessment |
|---|---:|---|
| Problem Fidelity | 9.5 | The mechanism directly addresses the measured endoscopic failure while preserving the released video prior and required splits. |
| Method Specificity | 9.4 | Equations, candidate geometry, dimensions, masks, initialization, selection, and inference are concrete and mutually consistent. |
| Contribution Quality | 9.0 | One focused mechanism with a valid finite-risk interpretation and strong falsifiability. Its ultimate value remains result-dependent. |
| Frontier Leverage | 9.0 | Appropriately retains SAV and is meaningfully distinct from AquaStereo, RobuStereo, RoSe, CMD, and StereoFlow. |
| Feasibility | 9.3 | The critical model interface is implemented and verified with negligible parameter cost; remaining work is the training intervention pipeline. |
| Validation Focus | 9.8 | Exceptional matched controls, locked evaluation, explicit failure conditions, and resistance to complexity rescue. |
| Venue Readiness | 6.5 | Low only because no positive Gate B–D evidence exists yet—not because of a remaining proposal defect. |

Weighted overall: **9.1/10**.

## Venue Readiness Below 7

- **Weakness:** No experiment yet demonstrates that better auxiliary candidate ordering improves final recurrent EPE or beats identical hard-radiance augmentation.
- **Required fix:** Run Gate A/B. If Gate B passes, proceed to the predeclared two-seed confirmation. This is an evidence gap, not a method-design blocker.

## Non-Blocking Test Improvements

- Extend the gradient test to verify that \(\nabla A\) becomes nonzero after one optimizer update to \(B\). The current test verifies only the expected initial state.
- Preserve the full-SAV zero-difference check as an automated integration test when practical.
- Assert or document at the candidate-reader call site that `small_patch=False`.

None of these changes should delay Gate A/B.

## Drift Warning

**No drift.**

The method remains centered on accurate, temporally stable endoscopic stereo video and does not inflate inherited SAV temporal behavior into a new temporal contribution.

## Final Committee Verdict

- **Proposal ready for falsification pilot:** Yes.
- **Core interface implementation ready:** Yes.
- **Paper evidence ready:** No.
- **Doctoral-level claim established:** No; that depends on Gate B–D.
- **Any remaining reason to redesign before experimentation:** No.

Further proposal polishing would now be avoidance behavior. The correct next action is to implement the surface-coupled environments and run the matched Gate A/B pilot.

**Status: READY.**

</details>
