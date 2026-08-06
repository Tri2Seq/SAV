# Round-3 Hostile Review: Position-Matched Cache Ablation

## Summary

The central control is now scientifically valid, provided it is implemented
exactly as intended: `use_cache=True`, a fresh `[None] * 24` cache for every
state-off frame, and the returned cache discarded. At `B=1`, the pinned
aggregator uses inferred cache length only to choose first-versus-later special
tokens. Temporarily copying the frozen later-frame token values into the
first-frame slots therefore makes the current-frame computation functionally
identical to ordered inference up to the point where ordered attention
concatenates preceding K/V. The only active difference is past K/V
availability.

The separately trained position-matched branch, official singleton branch,
training-only feature diagnostic, and ordered-trained/no-history inference
ablation form a strong triangulation for a single-seed screen. The d6/d7 gate is
now materially demanding for accuracy: 5% macro EPE, six of ten keyframes, and
directional Bad2/MAE.

One gap remains: d6/d7 confirms the accuracy gain but does not currently confirm
that the gain remains cache dependent. The paired inference ablation and
ordered-versus-no-history comparison must also be evaluated on d6/d7 before
advancing a mechanism claim. Without that, a candidate may pass confirmation as
an engineering replacement while its cached-context explanation remains
development-only.

Pilot implementation and smoke testing are authorized. The four training jobs
are conditionally authorized once the exact cache-off call, ten-keyframe
evaluator, external-module ownership, and integration-code hash are frozen in
the manifest.

## Assumptions

- Matched no-history uses `use_cache=True`, not the non-cache causal-mask path.
- Each matched no-history frame receives a newly allocated all-`None` cache,
  and its returned cache is never reused.
- Token substitution and restoration occur on one CUDA stream without
  concurrent calls, compilation, DDP, or shared-model inference.
- The feature diagnostic uses one frozen, explicitly defined feature stage and
  correlation protocol.
- All ten confirmation sequences are `d6_k1` through `d6_k5` and `d7_k1`
  through `d7_k5`.
- "External module absent from `model.parameters()`" is implemented by
  external ownership rather than ordinary `nn.Module` assignment.

## Scorecard

| Dimension | Score | Weight | Weighted |
|---|---:|---:|---:|
| Problem Fidelity | 9/10 | 15% | 1.35 |
| Method Specificity | 9/10 | 25% | 2.25 |
| Contribution Quality | 6/10 | 25% | 1.50 |
| Frontier Leverage | 8/10 | 15% | 1.20 |
| Feasibility | 8/10 | 10% | 0.80 |
| Validation Focus | 8/10 | 5% | 0.40 |
| Venue Readiness | 5/10 | 5% | 0.25 |
| **Overall** | **7.8/10** | **100%** | **7.75** |

## Principal Findings

1. **The position-matched control is functionally exact.** With a fresh cache,
   `S_true=1`, and the official code would select the first-frame tokens.
   Substituting exact copies of the frozen later-frame tokens makes the
   concatenated current-frame tokens equal to those used by ordered inference
   at later positions. Frame attention, DPT processing, precision, and hook
   location remain identical. Ordered alone supplies prior K/V to global
   attention.

2. **The control must remain on the incremental code path.** Calling
   `use_cache=False` would use a different block path and construct an
   attention mask, even for a singleton frame. The manifest must explicitly
   state `use_cache=True`, fresh empty cache, returned cache discarded.

3. **Temporary parameter mutation is acceptable but operationally delicate.**
   Under `no_grad`, single-stream execution, `finally` restoration, and bitwise
   pre/post assertions, it does not compromise the experiment. It is not safe
   with concurrent inference or shared module instances. Add an assertion that
   every global block receives `past_key_values=None` in the matched branch.

4. **The official singleton is a useful control.** Matched no-history versus
   singleton isolates learned later-frame-token role from history availability.
   Separate training introduces different optimizer trajectories, but that is
   appropriate for testing the best achievable system under each
   representation.

5. **The paired inference ablation is sufficient for development screening.**
   A loss of at least half the VDA-relative gain when history is removed from
   the ordered-trained system directly establishes operational dependence.
   Distribution shift alone could produce degradation, but the separately
   trained no-history branch and pretraining-only epipolar diagnostic address
   that alternative.

6. **Mechanism confirmation is incomplete on d6/d7.** The current confirmation
   gate compares ordered only with VDA. It can confirm a large replacement gain
   but not cached-context dependence. Evaluate ordered, separately trained
   matched no-history, and ordered-trained/inference-no-history on d6/d7 under
   the same one-time opening.

7. **The d6/d7 accuracy gate is defensible for a screen.** Five percent macro
   EPE plus six-of-ten directional improvement and Bad2/MAE direction is
   materially stronger than the previous sign-only rule. It still does not
   estimate seed repeatability, which the proposal now states correctly.

8. **Existing evaluation constants are a practical hazard.** Several
   repository scripts enumerate only eight confirmation keyframes, omitting
   `d6_k5` and `d7_k5`. The new evaluator must assert the exact ten-name set and
   fail if the count differs.

9. **Artifact reproducibility is now sound.** The source revision, source
   hashes, immutable Hugging Face revision, checkpoint size/hash, license, and
   split hash match the pinned local and remote artifacts.

10. **The transplant is implementable.** Strict-loading SAV before
    substitution and strict-loading all StreamVGGT keys is correct. The smoke
    test should additionally assert that saved SAV checkpoints contain no
    StreamVGGT keys and that resume reconstruction reattaches the same pinned
    producer.

11. **The bootstrap is appropriately limited.** Equal-sequence macro
    aggregation and a two-level paired bootstrap are reasonable for evaluation
    sampling uncertainty. With only three development sequences, the interval
    is descriptive rather than a substitute for seed replication.

12. **The proposal remains a gate, not a venue contribution.** Even a positive
    result establishes a focused empirical mechanism, not a new algorithm. The
    multi-seed prediction linking margin gain to EPE reduction is necessary but
    may still support an application or systems contribution rather than a
    top-general-venue method.

## Required Fixes for Dimensions Below 7

### Contribution Quality: 6/10

**Weakness:** Cached-context dependence is tested only on development; d6/d7
currently confirms performance but not the proposed mechanism.

**Concrete method-level fix:** During the one-time d6/d7 evaluation, require
ordered to beat the separately trained position-matched branch and require the
ordered-trained/no-history intervention to erase a preregistered fraction of
the confirmed gain. If only ordered-versus-VDA passes, advance explicitly as an
engineering result, not a mechanism result.

**Priority:** P0 before freezing the confirmation manifest.

### Venue Readiness: 5/10

**Weakness:** The work still introduces no method, and one-seed cache evidence
cannot support repeatability or a doctoral-level claim.

**Concrete method-level fix:** After the screen passes, run matched multi-seed
ordered/no-history experiments and test the preregistered per-sequence
margin-to-EPE prediction on branch-locked and external data. Keep claims at
"cached-context transfer" unless that relationship replicates.

**Priority:** P1 after a positive screen.

## Remaining Implementation Conditions

- Encode matched no-history as `use_cache=True`, fresh all-`None` cache, discard
  output cache.
- Instrument all 24 global blocks to verify no prior K/V enters the matched
  branch.
- Assert exact later-token equality at the aggregator input, not only token
  restoration afterward.
- Hash the integration wrapper and training/evaluation entry points in the
  manifest.
- Assert the confirmation evaluator receives exactly ten named sequences.
- Assert external weights are absent from optimizer groups, SAV state
  dictionaries, and saved checkpoints.
- Repeat the paired cache-removal intervention on d6/d7 if a mechanism result is
  to advance.

## Simplification Opportunities

- Keep the current four branches; each now has a distinct scientific role.
- Do not add wrong-history, shuffled-history, another backbone, or a learned
  adapter.
- Compute only aggregator and depth-head outputs.
- Treat the PIL-versus-tensor resize comparison as a recorded implementation
  audit, not another selection gate.
- Do not add formal mediation language.

## Modernization Opportunities

- Implement token substitution as a small context manager with single-stream
  and restoration assertions.
- Record the integration code commit alongside artifact and metric hashes.
- Add automated ordered-wrapper equivalence and ten-sequence firewall tests.
- Preserve the immutable safetensors workflow; do not revert to the moving
  `main` checkpoint or pickle checkpoint.

## Drift Warning

**GREEN: no material drift.** The thesis now matches the pinned implementation:
accumulated preceding-frame K/V context, not chronological-order sensitivity.
The accuracy problem, complexity budget, and claim boundary remain intact.

## Verdict

**REFINE**

The experimental design is now strong enough to authorize implementation,
smoke testing, and, after the stated assertions pass, the four 200-step pilot
jobs. It is not `READY` under the original rubric because the dominant
contribution and venue case remain conditional on results and multi-seed
confirmation. The remaining refinement is narrow: confirm cached-context
dependence, not merely accuracy, on d6/d7 and freeze the exact cache-off
implementation in the manifest.
