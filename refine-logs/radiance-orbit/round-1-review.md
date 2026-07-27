# Round 1 Strict Review

<details>
<summary>Full raw reviewer response</summary>

## Verdict

**RETHINK — overall 5.2/10.**

CROM has a legitimate problem anchor and unusually disciplined validation gates. However, the current dominant mechanism is not yet scientifically sound:

1. the proposed 17-way AAPC mapping is not an exact center-pixel disparity-candidate interface;
2. the aggregated energies are not logits or decision margins used by SAV;
3. geometry invariance does not imply equality of candidate-margin magnitudes;
4. “orbit” and “nuisance-tangent derivative” are presently mathematical overclaims;
5. relative to AquaStereo, the method still reads primarily as domain-specific corruption plus consistency regularization.

This is a potentially useful pilot, not yet a doctoral-level mechanism.

## Decisive Interface Audit

SAV wide AAPC produces \(4\times9\times9=324\) channels. Each channel compares

\[
\langle F_L(p+a),F_R(p+b-f(p))\rangle,
\qquad a,b\in[-4,4].
\]

Grouping by \(\delta=b-a\) is index-valid, with 17 bins and multiplicities \(9-|\delta|\). But it is **not** an exact center-pixel candidate volume. The channel votes for

\[
\delta=b-a=f(p)-f^\star(p+a),
\]

not generally \(f(p)-f^\star(p)\). The proposed interpretation only holds under a local-constant-disparity assumption. It breaks exactly at depth discontinuities, deformation boundaries, and high-curvature tissue—the pixels that matter most.

The exact pre-existing center-pixel interface is:

- retain only \(a=0\);
- average the four feature-group correlations over \(b\in[-4,4]\);
- obtain **9**, not 17, center-pixel candidate similarities.

In current channel ordering, these are channels 36–44 inside each 81-channel group.

Two further corrections are mandatory:

- Both nuisance branches must be evaluated at the **same flow anchor**. Their independently evolved recurrent flows are different coordinate systems, so equal candidate indices do not denote equal absolute disparities.
- Use a shared training-only anchor such as \(f_0=f^\star+\epsilon\), with \(\epsilon\in[-4,4]\), downsampled in the model’s sampler convention. Then the correct candidate is known exactly. Alternatively, use a detached clean-SAV trajectory shared by both branches.

Even after this correction, these values are raw feature similarities. The frozen `corr_mlp` does not consume the nine grouped values as a categorical candidate distribution. Therefore call them **candidate evidence similarities**, not logits or decision margins. Optimizing them is an auxiliary representation constraint, not direct regularization of SAV’s decision margins.

The pre-AAPC adapter is gradient-connected and feasible: applying one shared adapter before pooling changes all three AAPC scales while preserving the frozen context pathway. However,

\[
F+U\,\mathrm{GELU}(VF)
\]

is a nonlinear residual bottleneck adapter, not LoRA, and cannot be merged into a frozen linear weight. The proposal’s “same LoRA parameters” and “merged LoRA weights” statements are incorrect.

## Central Theoretical Objection

The valid statement is

\[
d(R(G,\nu))=d(G).
\]

It does **not** imply

\[
m(R(G,\nu_a),\delta)=m(R(G,\nu_b),\delta).
\]

Candidate confidence should legitimately decrease when clipping, saturation, specularity, or low illumination removes evidence. Two observations with the same geometry can have the same correct disparity but very different likelihood ratios. Enforcing equal margins may punish calibrated uncertainty and invite feature-norm shrinkage.

The phrase “finite-difference nuisance-tangent derivative” is also unjustified. The loss compares two independently sampled, potentially distant nuisance realizations; clipping is non-smooth; and the intervention family is not defined as a differentiable group action. This is counterfactual consistency, not an orbit-tangent derivative.

## Recommended Sharper Formulation

Yes: **worst-environment candidate-order supervision is substantially sharper and better justified than equality of margins.**

Replace pairwise magnitude equality with a physically bounded robust-ranking objective:

\[
\mathcal L_{\mathrm{robust}}
=
\max_{\nu\in\mathcal N_{\mathrm{endo}}}
\left[
\gamma-e_\nu(\delta^\star)
+\operatorname{LSE}_{\delta\neq\delta^\star}e_\nu(\delta)
\right]_+ .
\]

Use either a small sampled maximum or 2–3 projected ascent steps over explicit renderer parameters. This asks the correct candidate to remain ordered above competitors in the worst admissible radiance environment; it does not demand equal confidence across environments.

A defensible revised contribution would be:

> Physically constrained distributionally robust learning of stereo candidate ordering under view-asymmetric endoscopic radiance.

For this to exceed ordinary robust augmentation, the nuisance set must be physically constructed:

- define fields in a shared surface/correspondence coordinate system;
- transport shared components across left/right using ground-truth disparity;
- allow view-specific specular residuals tied to the same surface point;
- exclude or mask interventions that destroy identifiability through saturation or occlusion;
- fit the nuisance budget only from d1–7 statistics.

Independent image-plane highlight fields are not sufficient for a “geometry-preserving physical intervention” claim.

This revision is more distinct from AquaStereo: AquaStereo uses depth-conditioned diffusion, a clean teacher, disparity self-distillation, and additional perception features. A surface-anchored adversarial radiance set with worst-case candidate ordering would instead be a physically specified robust-optimization mechanism. Nevertheless, DRO itself is established; novelty must reside in the stereo-specific physical uncertainty set and its candidate-level consequence.

## Scores

| Dimension | Score | Assessment |
|---|---:|---|
| Problem Fidelity | 6.5 | Correct endoscopic radiance problem, but the mechanism is predominantly framewise despite a video-depth anchor. |
| Method Specificity | 4.0 | The 17-candidate claim, branch coordinates, margin semantics, and LoRA statements are technically incorrect. |
| Contribution Quality | 4.5 | Presently analytic augmentation plus consistency regularization; margin equality is not implied by the hypothesis. |
| Frontier Leverage | 6.0 | Sensibly retains SAV and avoids duplicating StereoFlow, but does not exploit SAV’s temporal computation as part of the new mechanism. |
| Feasibility | 5.5 | A corrected nine-candidate probe and adapter are feasible; current three-branch formulation and renderer are underspecified. |
| Validation Focus | 8.0 | Strong matched controls, leakage discipline, mechanism gates, and stop rule. |
| Venue Readiness | 4.0 | No mechanism-valid formulation or positive evidence yet; claims currently exceed the implementation object. |

Weighted overall: **5.2/10**.

## Required Fixes for Dimensions Below 7

### Problem Fidelity — Priority: High

- **Weakness:** Temporal coherence is evaluated but not modeled by the contribution. Temporally correlated augmentation alone does not make the mechanism video-specific.
- **Fix:** Either narrow the scientific claim to robust correspondence adaptation for a frozen video-stereo model, or define the worst radiance environment over an entire nuisance trajectory and require robust ordering across the recurrent video clip. Do not add a second temporal module.

### Method Specificity — Priority: Critical

- **Weakness:** The 17-bin aggregation mixes neighboring left pixels; nuisance branches use different recurrent anchors; raw similarities are called logits; nonlinear adapters are called mergeable LoRA.
- **Fix:** Use \(a=0\), nine candidates, one shared GT-jittered anchor, exact sign conventions, explicit masks, and “candidate evidence similarity” terminology. Call the trainable interface a residual bottleneck adapter.

### Contribution Quality — Priority: Critical

- **Weakness:** Margin equality is theoretically unsupported and collapses toward familiar consistency regularization.
- **Fix:** Replace it with worst-environment correct-candidate ordering under a physically derived uncertainty set. State one theorem/proposition-level claim: under bounded non-destructive radiance interventions, minimizing worst-environment ranking risk upper-bounds candidate mis-ordering risk. Do not claim a tangent derivative unless an actual differentiable local path is implemented.

### Frontier Leverage — Priority: High

- **Weakness:** The distinction from AquaStereo is currently loss location rather than scientific principle. CMD and StereoFlow are avoided, but that alone is not novelty.
- **Fix:** Make surface-coordinate, view-asymmetric radiance uncertainty plus adversarial candidate ordering the principle. SAV should provide the frozen temporal prior, not merely the checkpoint name.

### Feasibility — Priority: High

- **Weakness:** Three full recurrent branches are expensive, while the physical coupling of the intervention is unspecified.
- **Fix:** Use one clean-retention branch and one worst-of-\(K\) nuisance branch, alternating if memory requires. Compute the nine-candidate auxiliary probe at shared GT-jittered anchors without replaying every recurrent iteration.

### Venue Readiness — Priority: Critical

- **Weakness:** The proposal currently contains false interface and mathematical claims.
- **Fix:** Correct those claims before implementation. The first acceptance gate should be a one-clip test showing that the exact nine-way candidate order responds to adapter gradients and that robust ordering improves held-out radiance EPE beyond identical augmentation-only supervision.

## Simplification Opportunities

- Delete the second independently sampled nuisance branch; worst-of-\(K\) ranking makes pairwise equality unnecessary.
- Delete “orbit,” “tangent derivative,” “logits,” and “merged LoRA” unless later made literally true.
- Do not add a candidate head, diffusion renderer, teacher, or posterior model.
- Use one adapter before base-scale AAPC and pool it for coarser scales.
- Keep one decisive comparison: identical intervention and parameter budget, with versus without worst-environment candidate ranking.

## Modernization Opportunities

- Use differentiable, surface-anchored nuisance parameters and sampled/adversarial DRO rather than generic random corruption.
- Report environment-wise worst-group risk in addition to mean EPE.
- Calibrate the admissible nuisance set on d1–7 and freeze it before confirmation/test.
- Treat saturated, occluded, or out-of-support pixels as non-identifiable rather than forcing invariance.

## Drift Warning

**Yes.** The current proposal claims a video-depth contribution while introducing a frame-local matching regularizer. Either make the uncertainty environment a coherent video trajectory processed by SAV’s recurrence, or explicitly limit the novelty claim to endoscopic stereo correspondence robustness while treating SAV’s temporal prior as inherited.

## Final Committee Verdict

The revised AAPC idea is closer to implementable, but the claimed 17-way “exact candidate-margin interface” is still false. The defensible interface is a shared-anchor, center-left, nine-candidate similarity probe. Worst-environment candidate ordering is preferable to equality of margins and provides a cleaner physical story, but it becomes doctoral-level only if the endoscopic radiance uncertainty set is genuinely surface-anchored, theoretically justified, and empirically superior to identical augmentation-only training.

**Status: RETHINK, not READY.**

</details>
