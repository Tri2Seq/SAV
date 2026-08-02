# Round 2 Raw Review: Stereo-Conjugate Motion Memory

## Summary Assessment

The revision is substantially better focused. It preserves the problem anchor,
removes the circular LAS2-S depth gate, uses one consistent LAS2-L teacher,
reuses already-computed features, deletes unused modules, includes the closest
direct-registration baseline, and installs credible stop rules. It is now a
disciplined proposal worth the mandatory low-cost audit.

The central novelty claim remains too strong. Stereo conjugacy is a valid
equivariance/consistency constraint, but it does not by itself identify motion
or metric translation. The four-view objective adds additional image
observations, but with one left-reference depth teacher it does not add an
independent metric geometry measurement. Since left RGB-D reprojection already
has fixed metric points, the full graph principally improves conditioning and
robustness; it does not newly remove a scale gauge.

At its core, SC-MM remains an amortized learned stereo visual-odometry front end
attached to KMM. That can become a strong applied contribution if it recovers
substantial oracle-pose depth gain at broad support and materially outperforms
left-only RGB-D registration. It is not yet a distinct top-venue estimation
mechanism.

## Scores

| Criterion | Score |
|---|---:|
| Problem Fidelity | 9/10 |
| Method Specificity | 6/10 |
| Contribution Quality | 5/10 |
| Frontier Leverage | 8/10 |
| Feasibility | 6/10 |
| Validation Focus | 6/10 |
| Venue Readiness | 5/10 |

**Weighted overall score: 6.5/10. Verdict: REVISE.**

## Problem Fidelity

The revision stays tightly anchored to removing framewise telemetry while
retaining calibrated metric stereo memory. The allowed d6k1 EndoDAV diagnostic
supports the problem framing: rotation transfers, whereas translation scale and
learned intrinsics do not. This justifies retaining static `(K,B)` and adding a
metric stereo objective, but does not itself validate stereo conjugacy.

## Method Specificity

The four-view geometry is incomplete as written. `L0->Lt` and `L0->Rt` follow
from left-reference geometry, but `R0->Rt` and `R0->Lt` require an explicit
right proxy surface. The correct minimal construction is

\[
X_0^R=E X_0^L,\qquad u_0^R=\pi(K_R X_0^R),
\]

followed by forward splatting and z-buffering. The same construction at the
current frame defines right-target visibility. Right paths must be restricted
to splatted coverage and described as additional image observations of the same
left-derived surface, not an independent depth teacher. Swapped LAS2 inference
must not be assumed valid.

Use separate `K_L,K_R`, scale them to the feature grid, normalize every path by
its own support, replace sample skipping with a support-deficit loss, verify
LAS2-L/S feature compatibility, and replace the invalid Lie-algebra average by
the group midpoint

\[
T^*=T_L\exp\!\left(\tfrac12\log(T_L^{-1}\widetilde T_L)\right).
\]

## Contribution Quality

For a fixed rig with `E=(I,b)` and `T_L=(R,t)`,

\[
E T_L E^{-1}=(R,t+(I-R)b).
\]

The baseline-dependent signal is `(I-R)b`; it vanishes under pure translation
and is small under small rotation. Conjugacy admits infinitely many incorrect
pairs, including two identity poses. Parameterizing `t=Bv` improves numerical
conditioning but does not calibrate `v`.

The defensible mechanism claim is therefore:

> Two-eye temporal estimation plus calibrated cross-view reprojection improves
> the robustness and conditioning of amortized metric pose estimation, while
> conjugacy supplies an internal inconsistency signal.

It is not defensible to say conjugacy removes the monocular gauge. Required
decomposition: `LL+z`, `LL+RR+z`, `4v+z`, and `4v+z+conj`, plus a diagnostic
`4v+conj` without `z`. Stratify gains by `||(I-R)b||`.

## Frontier Leverage and Feasibility

Reusing frozen LAS2-L teachers, LAS2-S fallback, and one existing feature
extractor is appropriately minimal. The remaining risks are common-mode pose
failure, a low-support training dead zone, and unknown runtime. Shared left/right
weights make estimates correlated; conjugacy alone cannot detect identical
translation-scale collapse. Four-view feature residuals must carry this burden.

Required fixes:

- low/medium/high rotational-lever-arm scale audits;
- a common-mode injected scale-error stress test;
- support-deficit penalty `lambda_s max(0,0.4-c)^2` and an always-active coarse
  residual;
- right-proxy coverage measurement;
- end-to-end timing of correlations, pose inference, warps, z-buffer and gate.

## Validation Focus

Use dataset6 only for audit, loss selection, and threshold selection. Preserve
dataset7 as untouched development confirmation. Evaluate both a conjugate-right
scale sweep and independently perturbed left/right translations. The full
method need only be non-inferior in scale-minimum location when left-only is
already correct, but must improve identity-initialized 6-DoF recovery,
convergence basin, and downstream oracle-gap closure.

Retain EPE/DTCE as co-primary metrics, 30% oracle-gap closure, coverage floors,
risk-coverage plots, and common-mode false-confidence reporting.

## Is Stereo Conjugacy a Real Mechanism?

It is a real equivariance and consistency mechanism, not a standalone
metric-observability mechanism. It supplies two viewpoint-conditioned temporal
estimates, a known coordinate transform, an internal disagreement residual,
and sensitivity to eye-specific failures. It cannot determine motion without
image/depth residuals, determine translation scale under pure translation, or
detect common-mode collapse.

## Does the Four-View Objective Add Independent Information?

It adds image observations but no independent metric teacher. LL/LR compare a
left-derived surface against different current-eye features; RR/RL can add
right-source appearance after explicit proxy construction. The paths are
correlated measurements of the same surface, so their value is conditioning
and robustness, not four independent 3-D constraints.

## Is the Method Still Just Stereo VO?

Mechanistically, yes: it is learned direct calibrated stereo VO consumed by a
metric-memory renderer. It becomes compelling only if the stereo graph has a
causal downstream advantage over left RGB-D pose and direct registration.
Otherwise the conjugacy equation is algebraic dressing.

## Venue Readiness Requirements

- Full stereo estimation must improve over `LL+z`, not only EndoDAV.
- Cross-view and conjugacy terms must have separate causal value.
- Predicted pose must close at least 30% of EPE and DTCE oracle gaps.
- Accepted coverage must remain broad and include genuinely corrected pixels.
- Common-mode scale failures must be detected.
- The learned route must match direct registration at substantially lower
  runtime or exceed it in downstream depth performance.

The Flex/task-direction deletion is correct and should remain permanent.
