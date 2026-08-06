# Round 1 Review: Near-Field Epipolar Evidence

## Score /10

**7.0/10**

## Verdict

**Promising and now methodologically coherent, but still requires one focused
revision before implementation can support the near-field claim.**

NFEE is a substantial correction of Round 0. It is no longer an output-space
mixture of SAV and PPSNet: PPSNet supplies a score for each epipolar disparity
hypothesis, metric disparity remains the result of native stereo inference,
and SAV retains the only recurrent temporal state. This is a clear, minimal,
candidate-level binocular mechanism rather than a multi-expert route.

The remaining weakness is causal attribution. The present Gate 0 can establish
that `h_nf` is a useful correspondence representation, but it cannot yet
establish that its advantage comes from near-field lighting rather than from
PPSNet's learned monocular surface prediction, DINO semantics, or the extra
surface-construction pipeline. That distinction determines whether the title
is defensible.

## Progress against the Round 0 fatal weaknesses

1. **Output mixture: resolved.** PPSNet final disparity, affine alignment, and
   the clipped residual have been removed. NFEE reorders metric hypotheses
   before recurrent commitment.

2. **No binocular meaning for the gate: largely resolved.** `C_nf(x,delta)` is
   explicitly evaluated along the right epipolar line for every candidate.
   The one scalar per scale calibrates evidence rather than choosing between
   finished predictors.

3. **Generic pretraining confound: only partially resolved.** `h_rgb` is a
   necessary DINO control and the shuffles are useful sanity checks, but they do
   not isolate inverse-square attenuation or the normal-light construction.

4. **BridgeDepth overlap: resolved at the conceptual level.** Candidate-wise
   epipolar scoring is materially different from generic latent alignment and
   mixed-feature decoding. The implementation must preserve this distinction.

5. **Circular scale alignment: resolved.** No PPS output is fitted to SAV.

6. **Large-disparity clipping: resolved in principle.** The output is no
   longer bounded to `+-2 px`. However, sparse wide candidate evaluation is
   not yet specified sufficiently to be part of the first implementation.

7. **Adverse direct-fusion evidence: addressed.** Gate 0 tests the narrower
   candidate-level hypothesis without assuming that the failed output prior is
   useful.

8. **Temporal branch ambiguity: resolved.** The proposal reuses the original
   SAV recurrent memory and introduces no independent temporal model.

## Remaining weaknesses

### 1. Gate 0 does not yet isolate near-field lighting

`h_nf > h_rgb` would show that PPSNet's constructed surface representation is
better than its RGB DINO representation. It would not show which part of that
representation causes the gain. In particular, `h_nf` contains predicted
normals, a learned monocular shape prior, chromaticity, attenuation, and
specularity processing. Cross-frame shuffling only proves that spatial
correspondence matters. Tone perturbation and saturation only measure
robustness. Neither is a matched removal of near-field attenuation.

At minimum, Gate 0 needs a component intervention inside the same PPS
construction: full `h_nf` versus the same representation with the attenuation
field set to a constant or spatially permuted while preserving its marginal
distribution. Retain `h_rgb` and right-view shuffling as separate controls. If
full `h_nf` does not beat the attenuation-ablated version, the representation
may still be useful, but the defensible claim becomes *PPS surface epipolar
evidence*, not *leveraging near-field lighting*.

### 2. The GT-centered candidate set is insufficient for deployment relevance

Testing `d_gt + epsilon` directly measures local discriminability, which is a
good representation probe. It always inserts the correct candidate, however,
whereas recurrent inference can only select hypotheses it actually queries.
Gate 0 must report two quantities separately:

- GT-centered correct-versus-wrong margin, which tests representation quality;
- model-centered candidate recall and re-ranking on the candidates actually
  available around the current SAV estimate.

Without the second quantity, a strong margin may be unusable because the true
disparity is absent from the native AAPC window precisely in large-error
regions.

### 3. Direct left-right invariance of `h_nf` is assumed rather than derived

Normals, view direction, and light position are view dependent. The same
physical point need not produce identical constructed near-field fields in the
two cameras. Gate 0 makes this assumption falsifiable, which is acceptable for
a pilot, but the proposal should not call cosine agreement a likelihood before
calibration. Use the neutral term **near-field evidence score** until its
correct-disparity ordering is demonstrated.

The diagnostic must also use mutually visible, non-occluded pixels. Otherwise
right-view absence is mislabeled as a representation failure. All offsets must
be converted consistently between full image and PPS token resolution.

### 4. Score normalization and injection are underspecified

Per-frame median/MAD normalization does not explain over which pixels and
candidates statistics are computed, and it can allow frame composition to
change the effective evidence strength. A simpler candidate-local definition
is preferable:

`R_nf(x,delta) = C_nf(x,delta) - mean_delta C_nf(x,delta)`.

Then inject `beta_s * a(x) * R_nf` with a zero-initialized scalar. This preserves
candidate ordering, removes a candidate-independent offset, and leaves scale
calibration to `beta_s`.

The exact AAPC tensor receiving this residual must be named. PPMStereo's update
operator is not automatically a normalized discrete posterior; adding a scalar
score to an arbitrary feature channel would not have the claimed semantics.

### 5. Adaptive wide candidates are presently a second, vague mechanism

Changing the queried offsets or input dimensionality can require retraining the
update block and is not guaranteed to be accepted by the original recurrent
posterior. It also confounds whether gains come from NFEE or simply from a
wider search. Keep native hypotheses in the first implementation. Run the
wider-window version only as a matched second-stage experiment with SAV-wide
and NFEE-wide controls. The method should not claim large-error recovery until
candidate recall and this control pass.

### 6. Saturation expectations are internally inconsistent

The reliability term explicitly suppresses NFEE on saturated pixels. Gate 0
should therefore treat saturation as a deactivation/failure control, not
require the largest advantage there. The positive hypothesis should focus on
unsaturated low-texture, high-SAV-ambiguity, and large-disparity regions. A
predictable loss of evidence under localized saturation supports the physical
interpretation.

### 7. Gate thresholds remain too permissive

“Improves the margin or top-1 direction” permits a negligible change. Gate 0
must require a predeclared effect on both datasets6 and 7, not merely the same
sign. Clip-level paired uncertainty is preferable because pixel counts greatly
overstate sample size.

Gate 1 must compare against the identical SAV checkpoint and training schedule.
The separately routed best pure-RGB system can be reported as a stronger
external baseline, but it is not a clean causal control for an internal NFEE
injection.

## Minimal acceptable revision

Keep the architecture exactly as proposed, with four restrictions:

1. Freeze PPSNet and use one precisely named `h_nf` layer and one matched
   `h_rgb` layer. Document their stride, channels, and the deterministic
   normalization used before cosine scoring.

2. Use candidate-centered residual evidence
   `R_nf = C_nf - mean_delta(C_nf)` and inject it at one explicitly named AAPC
   correlation tensor through only one zero-initialized scalar per existing
   scale. Do not introduce the two-layer calibrator in the first pilot.

3. Restrict the first learned experiment to the unchanged native candidate
   set. Treat adaptive widening as a later ablation with a width-matched SAV
   control, not as part of the core method.

4. Strengthen Gate 0 with one attenuation-specific matched intervention and
   one deployment-relevant model-centered test.

The minimum Gate 0 matrix is therefore:

| Evidence | Purpose |
|---|---|
| native SAV | stereo reference |
| `h_rgb` | generic DINO/semantic control |
| full `h_nf` | proposed evidence |
| `h_nf` with attenuation constant or spatially permuted | near-field attenuation intervention |
| full `h_nf` with right view shuffled | correspondence sanity control |

For every row, report GT-centered margin/top-1 and model-centered candidate
recall/re-ranking on mutually visible pixels. Report aggregate results and
unsaturated low-texture, high-SAV-ambiguity, and large-disparity strata.

Pass only if full `h_nf`:

- beats `h_rgb` on both dataset6 and dataset7;
- beats the attenuation-ablated representation in the predeclared hard strata;
- improves re-ranking of actual SAV-error pixels rather than only easy pixels;
- shows a consistent clip-level paired effect, not only pixel-pooled
  significance;
- loses the effect under right-view shuffling and deactivates predictably under
  saturation.

These conditions isolate the intended mechanism much more strongly without
adding a trainable network.

## Decision on Gate 1

If the strengthened Gate 0 passes, training only `beta_s` is a well-controlled
and sufficiently minimal pilot. The 5% EPE target, separate dataset6/dataset7
Bad2 improvement, and DTCE non-inferiority are appropriate. Replace the
undefined “half of candidate-level oracle gain” with a measurable endpoint:
NFEE must recover at least half of the EPE reduction achieved by oracle
re-ranking over the *same available candidate set*. This oracle must not insert
GT or additional candidates.

If scalar NFEE fails despite a strong candidate re-ranking oracle, the next
question is the exact recurrent integration point, not a larger reliability
head. If the actual-candidate oracle itself is weak, stop the mechanism.

## Final assessment

NFEE is now an elegant and potentially defensible binocular mechanism. It has
a clearer novelty boundary than late fusion and a direct failure test before
training. It is not yet ready for a high novelty score because the proposed
controls establish “PPS representation helps correspondence” more readily than
“near-field lighting supplies new binocular evidence.” One matched attenuation
intervention, one actual-candidate analysis, and a precise AAPC injection point
are the minimum changes needed before execution.
