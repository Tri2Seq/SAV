# Round 3 Strict Review: Gate 0 Is Nearly Auditable, but Promotion Is Not Yet Safe

## Overall assessment

Round 2 fixes most of the technical defects that made the previous support
probe uninterpretable. The updated artifact now has a real datasets8--9 lock,
uses accurately named PPMStereo feature paths, runs the matched PPMStereo
baseline in the same process, preserves candidate validity through the oracle,
uses finite interior-only subpixel fitting, reports the requested support
statistics, and removes the circular final-prediction atom. The proposal also
correctly calls cosine scores energies rather than likelihoods or probability
mass. These are substantive repairs, not cosmetic changes.

The corrected Gate 0 is therefore close to being worth running. It is not yet
a valid automatic promotion gate, for three reasons:

1. The code can set `promotion.pass = true` for `official_s16_sst`, even though
   the proposal declares that mode noncausal and diagnostic-only. It can also
   promote with `topk != 4`, a different NMS radius, or an arbitrary/easy clip
   subset. The numeric thresholds are present, but eligibility is not bound to
   the preregistered experiment.
2. The reported CUDA runtimes are not valid timings because CUDA work is
   asynchronous and the timers have no synchronization. Peak memory is reset
   before the baseline and read only after proposal extraction, so it is the
   combined maximum rather than a proposal-specific measurement.
3. Primary EPE/Bad metrics are correctly averaged per frame, but the
   wrong-top1/correct-alternative statistic that controls promotion is still
   concatenated across pixels inside each clip. It is therefore not using the
   same per-frame weighting policy.

There is also a sign error in the fitted parabolic peak value. It does not alter
the present coordinate-only oracle because the returned weights are discarded,
but it would corrupt evidence initialization if this extractor is reused in
Gate 0b.

The verdict remains **REVISE**, with a materially improved score of **7.2/10**.
No CSEA training should start yet. The remaining P0 repairs are small and
localized; after they are made, the next evidence-producing action should be
one seed-0 Gate 0 run on a frozen datasets1--7 development manifest.

The authoritative data protocol is respected here: datasets1--7 may be used
for development and training, while datasets8--9 are the unique untouched
test. No deduction is made for the older datasets1--5 / datasets6--7
convention.

## Weighted score

| Dimension | Weight | Score | Weighted contribution |
|---|---:|---:|---:|
| Problem Fidelity | 15% | 8.0/10 | 1.200 |
| Method Specificity | 25% | 7.5/10 | 1.875 |
| Contribution Quality | 25% | 7.0/10 | 1.750 |
| Frontier Leverage | 15% | 7.5/10 | 1.125 |
| Feasibility | 10% | 6.5/10 | 0.650 |
| Validation Focus | 5% | 6.0/10 | 0.300 |
| Venue Readiness | 5% | 5.5/10 | 0.275 |
| **Weighted overall** | **100%** |  | **7.175/10 = 7.2/10** |

## Round 2 P0 verification

| Requested repair | Status | Evidence and remaining issue |
|---|---|---|
| Reject datasets8--9 in code | **PASS** | `clip_path` rejects every dataset ID above 7 at lines 80--85. |
| Use accurately defined feature modes | **PASS** | Lines 129--137 implement raw stride-4, explicitly average-pooled framewise stride-8, and the released pooled stride-16 SST path. The stride-8 mode is correctly named framewise rather than official fused PPMStereo stride-8. |
| Keep noncausal SST diagnostic-only | **PARTIAL / P0** | The payload labels `official_s16_sst` noncausal at line 377, but lines 370--389 still allow it to pass promotion and route to Gate 0b. |
| Generate a same-run PPMStereo baseline | **PASS** | Lines 220--264 use the same loaded checkpoint and exact resized tensors, then assert T and target shape. This closes the cached-prediction provenance problem. |
| Match validity and per-frame primary metrics | **PASS for EPE/Bad; PARTIAL for promotion statistic** | Lines 293--317 use the same finite-positive target/prediction mask and `summarize` averages primary metrics per frame. Lines 319--330 still concatenate mechanism statistics across pixels within a clip. |
| Deterministic NMS and candidate validity | **PASS with a P1 plateau caveat** | Lines 166--207 retain `mode_valid`, sequentially suppress neighbors, and mask unsupported modes before the oracle. Equality-based local maxima can still produce several atoms from a long flat plateau if their spacing exceeds the radius. |
| Safe subpixel coordinates | **PASS for coordinates; FAIL for fitted score** | Lines 185--202 require finite interior, strictly concave triples and use zero offset otherwise. Line 203 uses the wrong sign for the fitted vertex value. |
| Correlation-only oracle; isolate post-hoc prediction mode | **PASS** | The prediction-mode option has been removed. All oracle atoms now come from the explicit correlation tensor. |
| Numeric promotion condition | **PARTIAL / P0** | The 0.75 EPE ratio and 10% recoverable-ambiguity thresholds are implemented at lines 370--373, but the code does not require causal mode, K=4, or a frozen run configuration. |
| Report latency and peak memory | **FAIL / P0 for the reported measurements** | Fields exist at lines 332--336, but the CUDA timing is asynchronous and the peak-memory interval combines baseline and proposal execution. |

## 1. Problem Fidelity — 8.0/10

The proposal stays focused on calibrated stereo video rather than drifting to
monocular plausibility. Gate 0 uses only rectified left/right RGB and existing
PPMStereo components. It introduces no pose, optical flow model, external
monocular model, or privileged sensor input. The explicit datasets8--9 lock is
now present in the executable artifact, not only in prose.

The causal boundary is substantially clearer. `framewise_s4` and
`framewise_s8` are current-pair observations; `official_s16_sst` is honestly
labeled noncausal because the released SST block attends over the full temporal
dimension. This agrees with the [official PPMStereo
implementation](https://github.com/cocowy1/PPMStereo/blob/master/models/core/ppmstereo.py),
where SST is applied on pooled 1/16 features, and with its full temporal
attention update implementation.

The remaining fidelity defect is executable rather than conceptual: the
noncausal diagnostic can still trigger the code's promotion flag. A JSON label
that says `causal_observation: false` does not prevent a downstream launcher or
researcher from following `next_gate: Gate 0b causal mode survival`. Promotion
must be impossible for this mode.

Concrete fix: define a single `eligible_for_promotion` boolean and require it in
`promotion_pass`. At minimum it must require a framewise feature mode and K=4.
It should also require the frozen Gate 0 clip manifest and preregistered NMS,
input-size, disparity-range, and iteration settings. Report both
`thresholds_pass` and `eligible_for_promotion` so a useful diagnostic result is
not conflated with method promotion.

Priority: **P0 for the causal gate; P1 for the eventual full-system causal
claim, which still requires a causal decoder path or a deliberately narrower
claim about only the CSEA update.**

## 2. Method Specificity — 7.5/10

The refinement is now precise about what is being tested. The three feature
modes correspond to concrete tensors. The support object is correlation-only
K=4. Candidate validity remains attached to each atom. The proposal explicitly
separates current uncalibrated energies from the future normalized evidence
update. It also states that Gate 0b, not Gate 0, must show causal survival and
rank reversal before training.

The implementation matches the intended support calculation in the important
places:

- disparity uses `x_left - x_right` and rejects negative or over-range cells;
- local candidates are selected without GT;
- unsupported top-K slots remain invalid and are set to infinite error;
- subpixel displacement is applied to the right coordinate before conversion
  to native-pixel disparity;
- primary oracle, top-1, and PPMStereo metrics use the same frame mask.

One mathematical bug remains at line 203. Given

`offset = 0.5 * (previous - following) / denominator`,

the value of the fitted parabola at its vertex is

`value - 0.25 * (previous - following) * offset`,

not the implemented addition. For a valid concave peak, the current expression
usually lowers the peak score when the fitted vertex should raise it. The
minimum repair is to change `+` to `-` on line 203 and add one synthetic
off-center parabola check. Because `evaluate_clip` currently discards the
weights at line 271, this error does not change the present Gate 0 oracle; it is
P0 before Gate 0b evidence accumulation, not a reason to discard a coordinate
support result.

The remaining specification debt is correctly deferred but must not be skipped:
Gate 0b needs an exact basin-assignment rule, a fixed temperature, and a defined
transport validity rule. Gate 1 needs the promised adapter rather than assuming
the released `flow_init` branch works.

## 3. Contribution Quality — 7.0/10

The contribution has become clean enough to falsify. It is no longer a generic
learned hidden state: the history consists of a fixed number of disparity
coordinates and scalar evidence scores, and the key claim is that retaining
alternatives permits later observations to reverse an initially wrong mode
ordering. Removing the final PPMStereo prediction atom is crucial because it
prevents a completed decoder output from entering the alleged pre-decoder
posterior.

Gate 0 still establishes only representational headroom. A high oracle recall
can be produced by independent broad per-frame search and says nothing about
whether causal evidence can preserve or select the right alternative. The
proposal acknowledges this limitation and routes next to Gate 0b. The paper's
novelty therefore remains conditional on observed basin survival and rank
reversal, followed by K=4 beating K=1/reset/shuffled-evidence controls under an
identical decoder.

The equality-based local-max mask at lines 162--165 is a smaller contribution
quality risk. A long equal-score plateau can yield multiple retained cells after
radius-1 suppression, although they represent one flat basin rather than
distinct hypotheses. This will more often waste K than fabricate unsupported
coordinates, but it makes “four modes” imprecise. Collapse connected plateau
components to one deterministic representative, or define modes as
radius-separated support points and avoid making a distinct-basin claim.

## 4. Frontier Leverage — 7.5/10

The method uses PPMStereo where it is strongest—pretrained stereo features and
the existing iterative backbone—while making one targeted change at the point
where temporal stereo methods usually collapse or hide uncertainty. This is
better frontier leverage than training a new endoscopy-specific network from
scarce labels.

The comparison boundary is now credible: versus temporal feature/cost
aggregation, CSEA claims an inspectable multimodal disparity state; versus
single-frame multimodal cost volumes, it claims causal transport and evidence
reordering; versus generic learned fusion, it forbids unrestricted historical
tokens. The official noncausal SST path remains useful as an upper diagnostic
for feature quality, provided it cannot promote the causal route.

The eventual paper still needs evidence that gains arise from persistent
alternatives rather than simply stronger current-frame correlation or the
unchanged temporal decoder. Gate 0b and the planned K/reset/shuffle controls are
the right tests; adding more modules or baselines before those gates would not
improve the idea.

## 5. Feasibility — 6.5/10

### Specific weakness

The default SCARED-shaped path is statically coherent, and no unconditional
default-path exception was found. However, an end-to-end run was not possible
in the review shell because its default Python environment does not expose
Torch. Therefore this review does not certify GPU execution.

More importantly, the reported performance measurements are invalid:

- lines 255--259 and 265--281 surround asynchronous CUDA launches with
  `time.perf_counter()` but never call `torch.cuda.synchronize()`;
- peak-memory statistics are reset once at line 254, before baseline inference,
  and read after proposal extraction at line 282, so `peak_memory_mib` is not
  proposal memory or incremental overhead;
- the CLI accepts `--topk 0`, which creates a zero-length mode dimension and
  fails at `error.min(axis=0)` on line 301;
- the CLI accepts `--max_frames 0`; all three length checks then pass, followed
  by `left_paths[0]` failing on line 98;
- arbitrary input sizes are accepted even though PPMStereo's multiscale path
  may require divisible spatial dimensions. The default 512-by-640 SCARED
  resize is safe, but a nonconforming `--input_height` can fail at the model
  call on line 229.

### Concrete method-level fix

Synchronize immediately before starting and before stopping each CUDA timer.
Read the baseline peak, reset peak statistics again, then time and read the
proposal peak separately. Report at least baseline seconds/peak, proposal
seconds/peak, and incremental proposal memory relative to the resident model.

Add minimal argument validation after parsing:

- `topk >= 1`;
- `max_frames >= 1`;
- `nms_radius >= 0`;
- positive input height and disparity range;
- either pad through the same PPMStereo padding path for both baseline and
  features, or reject input height/width not divisible by the required stride.

These are small checks against directly reachable failures, not a request for
repository-wide defensive scaffolding.

### Priority

**P0 for synchronized timing and `topk`/frame-count validation before a costly
run; P1 for general-size padding if only the default SCARED resolution is used
in Gate 0.**

## 6. Validation Focus — 6.0/10

### Specific weakness

The gate now has useful numeric thresholds, a matched baseline, and the right
support metrics. Nevertheless, `promotion_pass` checks only two observed
numbers. It does not check whether the run is an eligible causal K=4 run or
whether the input clips and settings match the preregistration. An investigator
could run one favorable clip, choose `official_s16_sst` or K=8, cross the two
thresholds, and receive an automatic instruction to enter Gate 0b.

The second weakness is weighting. `summarize` at lines 211--217 correctly gives
each frame equal weight for EPE/Bad1/Bad2. In contrast, lines 319--330 concatenate
all valid pixels inside a clip before computing recall, ambiguity frequency,
1-pixel gain, and valid-mode count. Since valid-pixel counts vary by frame, the
promotion-driving 10% statistic is not a per-frame mean. The later clip macro
does not repair this within-clip imbalance.

Finally, the probe records filenames but does not assert an explicit frozen
manifest beyond the user-supplied list. The same-run ordering makes frame
identity internally consistent; the missing piece is selection discipline, not
prediction alignment.

### Concrete method-level fix

Compute every mechanism percentage per frame, then average frames and clips
using the declared policy. Split gate logic into:

1. `thresholds_pass`: the 0.75 oracle-EPE ratio and 10% ambiguity criterion;
2. `eligible_for_promotion`: causal framewise mode, K=4, fixed NMS and other
   preregistered settings, and exact frozen datasets1--7 clip manifest;
3. `promotion_pass = thresholds_pass and eligible_for_promotion`.

Keep diagnostic runs in the JSON, but force their `next_gate` to `STOP` or
`DIAGNOSTIC_ONLY`. Freeze the representation/configuration after Gate 0 and use
a disjoint datasets1--7 development cohort for Gate 0b if enough clips are
available. This preserves the user's data protocol while reducing selection
bias.

### Priority

**P0.** The current numerical result could be correct while the automatic
decision attached to it is wrong.

## 7. Venue Readiness — 5.5/10

### Specific weakness

The narrative is paper-shaped, but there are still no reported Gate 0 results,
no implemented Gate 0b transport/evidence update, no measured rank reversals,
no smoke-tested PPMStereo initializer adapter, and no K/reset/shuffle comparison.
The artifact currently supports a proposal and an evaluation plan, not a method
claim.

The runtime objective is also part of the research problem—real-time metric
stereo video depth—but the current timers cannot establish latency and the
row-wise all-pairs epipolar implementation may be too slow. That is acceptable
for a zero-training probe only if the probe is clearly separated from the
eventual deployed implementation.

### Concrete method-level fix

Make the four local code corrections, run the frozen seed-0 Gate 0 once, and
stop if either preregistered threshold fails. If it passes, implement only Gate
0b's fixed transport and normalized evidence update. Require correct-mode
survival and actual score-order reversals before building the training path.
Only then smoke-test the adapter and run the minimal K=4 versus K=1/reset/shuffle
experiment. Datasets8--9 must remain untouched until all development choices
are frozen.

### Priority

**P0 overall, but sequential: do not implement Gate 1 merely to improve paper
completeness before Gates 0 and 0b pass.**

## Line-specific code corrections

### P0. Promotion eligibility loophole: lines 370--389

Current behavior: any feature mode, K, NMS radius, or clip list can satisfy the
two numerical comparisons and set `next_gate` to Gate 0b.

Minimum fix:

```python
eligible_for_promotion = (
    args.feature_mode in {"framewise_s4", "framewise_s8"}
    and args.topk == 4
    and args.nms_radius == PREREGISTERED_NMS_RADIUS
    and args.clips == PREREGISTERED_CLIPS
)
thresholds_pass = (
    macro["oracle"]["epe"] <= 0.75 * macro["baseline"]["epe"]
    and macro["mode_recall"]["wrong_top1_correct_alternative"] >= 10.0
)
promotion_pass = eligible_for_promotion and thresholds_pass
```

Also include both component booleans in the output. If clip order is not meant
to matter, compare normalized tuples/sets while rejecting duplicates.

### P0. Invalid CUDA timing and mixed peak memory: lines 254--282

Minimum fix: synchronize before and after each timed region; record the baseline
peak; reset peak statistics after baseline; then independently record proposal
peak. Do not label a launch-time interval as inference latency.

### P0 before Gate 0b. Fitted peak-value sign: line 203

Replace:

```python
fitted_value = value + 0.25 * (previous - following) * offset
```

with:

```python
fitted_value = value - 0.25 * (previous - following) * offset
```

### P0. Promotion statistic weighting: lines 319--330

Replace within-clip concatenation with a mean of per-frame percentages for
recall, wrong-top1/correct-alternative, baseline gain, and valid-mode count.
This makes the decision statistic follow the same fair frame weighting as the
primary metrics.

### P0/P1. Reachable CLI failures: lines 25--43, 98, and 301

Reject `topk < 1` and `max_frames < 1` immediately. Reject a negative NMS radius
and nonpositive image/disparity settings. Either constrain or consistently pad
non-divisible input dimensions. These conditions are accepted by the current
CLI and can fail before producing a result; the default SCARED parameters are
not implicated.

## Simplification opportunities

- Do not add a generalized experiment framework. One frozen Gate 0 config,
  plus explicitly non-promotable diagnostics, is enough.
- The current correlation-only extractor is sufficient for support testing.
  Do not implement calibrated evidence, transport, or decoder injection until
  the corrected support thresholds pass.
- Keep `framewise_s4` and `framewise_s8` as the only causal representation
  candidates. The official SST mode should remain a labeled diagnostic, not a
  branch of the causal method.

## Modernization opportunities

The only modernization justified now is measurement correctness: use CUDA
events or synchronized wall-clock timing and separate peak-memory regions.
Vectorizing the row loop or writing a custom kernel should wait until the probe
passes scientifically and measured proposal cost is actually a bottleneck.

## Drift warning

The largest drift risk is redefining a successful support oracle as evidence
for temporal inference. Gate 0 can establish only that K=4 current-frame
candidates contain useful alternatives. It cannot establish that causal
transport preserves them, that accumulated evidence selects them, that the
decoder uses them, or that the system is real-time. Those are separate gates.

The second drift risk is allowing a noncausal SST diagnostic, a larger K, or a
hand-selected clip subset to become the reported “passing” configuration. The
proposal's written restrictions are good; the executable decision must enforce
them.

## Required revision order

1. Bind promotion to causal framewise K=4 and the frozen Gate 0 configuration.
2. Make the promotion statistic per-frame fair.
3. Correct synchronized timing and separate memory intervals.
4. Fix the fitted-score sign and add minimal CLI validation.
5. Run the seed-0 Gate 0 once on the frozen datasets1--7 development manifest.
6. If and only if it passes, implement and run zero-training Gate 0b.
7. If and only if Gate 0b shows survival and rank reversal, build the minimal
   PPMStereo adapter and Gate 1 controls.

## Verdict

**REVISE — 7.2/10.**

Most previous P0 implementation defects are fixed. The remaining blockers are
localized and should not motivate a redesign. However, the current script can
promote an ineligible noncausal or non-K=4 run, its promotion statistic is not
fully per-frame fair, and its latency/memory evidence is invalid. Correct those
items before running Gate 0 at scale or authorizing CSEA training.
