# Round 2 Strict Review: Causal Sparse Evidence Accumulation

## Overall assessment

The refinement is substantially better than Round 1. It removes the unrestricted token, masked auxiliary objective, free-form decoder injection, learned transport, and differentiable pruning. The proposed state is now an auditable set of disparity coordinates and scalar evidence values. This is the first version for which the “delayed commitment” thesis is technically intelligible and potentially distinct from generic feature memory.

However, `evaluation/probe_ppm_sparse_posterior.py` does **not yet constitute a valid Gate 0**. It is a useful prototype, but several implementation choices can make the oracle incomparable to PPMStereo or unusable by the later causal mechanism:

1. Two of the three SST feature configurations do not reproduce PPMStereo's native feature path. Official PPMStereo applies `forward_sst_block` only at 1/16; its 1/8 feature is a fusion of pooled 1/4 features and upsampled transformed 1/16 features, while its 1/4 correlation uses raw `fnet` features. The probe directly applies the trained 1/16 SST block at 1/8 and 1/4.
2. All `--use_sst` variants process the full clip with unmasked temporal attention and are noncausal. They cannot validate a causal observation model.
3. Cached PPMStereo predictions are not tied to the checkpoint, resize path, window, iteration count, or frame mapping used by the probe. Candidate features and the claimed matched baseline can come from different inference pipelines.
4. Invalid or duplicate peaks can enter top-K, and the oracle ignores peak validity. Boundary extrapolation and invalid `-inf` slots can therefore create candidate coordinates that were never supported by the correlation tensor.
5. `--include_prediction_mode` inserts the final full-resolution PPMStereo output into the K-atom oracle. This makes the oracle no worse than PPMStereo by construction, but that atom is not available before the PPMStereo decoder that CSEA is supposed to initialize. It is a circular two-pass/output-fusion diagnostic, not support for the proposed mechanism.

The proposal has moved from **RETHINK** to **REVISE**. The mechanism is worth testing, but Gate 0 must be repaired before any result from it is used for promotion.

The authoritative protocol is respected in this review: datasets1--7 may be used for development and training; datasets8--9 are the unique untouched test. No score is deducted for the old datasets1--5 / datasets6--7 convention.

## Weighted score

| Dimension | Weight | Score | Weighted contribution |
|---|---:|---:|---:|
| Problem Fidelity | 15% | 7.5/10 | 1.125 |
| Method Specificity | 25% | 6.0/10 | 1.500 |
| Contribution Quality | 25% | 6.5/10 | 1.625 |
| Frontier Leverage | 15% | 7.0/10 | 1.050 |
| Feasibility | 10% | 5.5/10 | 0.550 |
| Validation Focus | 5% | 4.5/10 | 0.225 |
| Venue Readiness | 5% | 4.5/10 | 0.225 |
| **Weighted overall** | **100%** |  | **6.30/10** |

## 1. Problem Fidelity — 7.5/10

### Strength

The inference inputs remain rectified stereo RGB video only. There is no pose, calibration, external flow, external monocular depth, second model, or unrestricted hidden memory owned by CSEA. Datasets8--9 are explicitly reserved for the final test.

### Specific weakness

The word “causal” is not currently true of the full proposed path. In the released PPMStereo implementation, `forward_sst_block` applies `TimeAttnBlock` across the complete T-frame tensor without a causal mask. The official attention implementation computes full `T × T` attention. The unchanged PPMStereo decoder also aggregates temporal memories over the clip. Thus the current system may have a causal scalar state layered between a noncausal observation encoder and noncausal decoder, but it is not a causal stereo-video system.

The probe also accepts arbitrary clip names and contains no code-level rejection of datasets8--9. The written protocol is correct, but the immediate artifact does not enforce it.

Runtime fidelity remains unverified. The stride-4 all-pairs epipolar calculation is large and the row-wise Python loop can be slow even if peak memory is bounded.

### Concrete method-level fix

- Decide and state whether “causal” modifies only the CSEA update or the deployed system. For a full-system causal claim, use current-pair `fnet` observations and a causal/single-frame decoder, or run every temporal PPMStereo component prefix-only.
- For Gate 0, make framewise `fnet` features the primary causal observation. Treat full-clip SST only as a separately labeled noncausal diagnostic.
- Reject dataset IDs above 7 inside `clip_path` during development.
- Add measured latency and peak-memory fields to each representation result.

### Priority

**P0 for causal-claim integrity and d8/d9 lock; P1 for runtime.**

## 2. Method Specificity — 6.0/10

### Strength

The persistent state is now exact: `[B,H,W,4]` disparity coordinates and scalar evidence, with no other CSEA-owned history. Proposal, transport, union, observation update, merge, prune, and decoder output are described in a coherent order. The deletion of `z` and the evidence embedding closes the largest Round 1 loophole.

### Specific weakness

Several claimed mathematical objects are not yet defined by the implementation:

- Cosine similarity in `[-1,1]` is called a log likelihood, but no temperature, normalization over disparity, or probabilistic calibration converts it into `log p(I_t^L,I_t^R | d)`.
- A peak score is not probability mass. Log-sum-exp merging of point scores is not automatically “mass-conserving,” especially when broad and narrow basins receive one atom each.
- The three-point fitted coordinate is returned with the integer-bin peak value, not the fitted vertex score.
- Fixed feature transport is described but not implemented or shape-specified.
- The PPMStereo integration is not demonstrated. Although upstream `forward` exposes a `flow_init` argument, the released branch skips the 1/16 and 1/8 initialization path when `flow_init` is supplied and appears to leave later variables undefined. The proposal cannot assume this hook works without a tested adapter.

The feature extraction function is also not an exact PPMStereo multiscale extractor. The official path is:

- 1/16: pool 1/4 features by 4, then SST;
- 1/8: average pooled 1/4 features with upsampled transformed 1/16 features;
- 1/4: raw `fnet` stereo features for correlation.

The probe instead pools to the requested stride and then optionally applies SST at that same stride.

### Concrete method-level fix

Define an energy filter unless and until likelihood calibration is implemented:

`ell_t = ell_{t-1} + log_softmax(C_t / tau, disparity)[mu_t]`,

with a fixed, preregistered `tau`. If the method claims posterior mass, define each atom's mass as the log-sum-exp over its NMS basin rather than the raw peak height.

Implement three named feature modes rather than `stride + use_sst`:

1. `framewise_s4`: raw `fnet` output;
2. `framewise_s8`: average-pooled raw output;
3. `official_s16_sst`: pooled output followed by the official SST block.

If an exact official 1/8 representation is required, construct it using the official 1/16-to-1/8 fusion formula. Do not apply the 1/16-trained SST block directly at 1/8 or 1/4 and call it a native PPMStereo feature.

Before Gate 1, add a smoke-tested `flow_init` adapter that produces exactly T aligned outputs and document sign, scale, and shape.

### Priority

**P0.**

## 3. Contribution Quality — 6.5/10

### Strength

The refinement now has one mechanism-level object rather than contribution sprawl. A fixed-budget distribution over explicit disparities, updated by a transition and current stereo evidence, is materially more specific than a generic temporal tensor. The K=1, reset, and shuffled-weight falsifiers are appropriate.

### Specific weakness

The strongest “just temporal cost aggregation” attack still survives at the system boundary. SST can temporally aggregate features before atoms are proposed, and PPMStereo aggregates temporal cost features after CSEA collapses to MAP. Therefore useful history can bypass the explicit posterior even though it cannot bypass it inside the CSEA module.

More seriously, `--include_prediction_mode` is incompatible with the mechanism graph. The option reserves one atom for PPMStereo's final full-resolution MAP while CSEA is supposed to run before PPMStereo's coarse decoder. Using that option in the promotion oracle would test a two-pass union of a finished prediction and correlation alternatives, not the proposed sparse prior.

Finally, candidate support alone does not show delayed commitment. A high top-K oracle can arise from broad independent per-frame search even when history contains no observable signal capable of selecting the correct alternative.

### Concrete method-level fix

- Use correlation-only K=4 as the sole promotable Gate 0 oracle.
- Report `PPMStereo MAP + three alternatives` only as a labeled complementarity diagnostic; it cannot satisfy the support gate and cannot define the inference state.
- Use framewise current-pair observations for the main causal claim. Hold SST and the decoder identical across all controls, and separately show the effect survives when upstream temporal aggregation is removed.
- Require verified basin reversals: previous/current score-ranked MAP wrong, a lower-ranked atom correct, both survive causal transport, accumulated evidence reverses their ordering, and K=1/reset controls remain wrong.

### Priority

**P0.**

## 4. Frontier Leverage — 7.0/10

The refinement now acknowledges the important nearest neighbors: Parameterized Cost Volume for per-frame multimodal disparity, TC-Stereo and Stereo Matching in Time for temporal disparity/state propagation, CODD for learned motion/fusion, BiDAStereo for aligned temporal costs, SAV for clipwise recurrent aggregation, and PPMStereo for cost-feature memory.

The proposed boundary is defensible in principle: CSEA transports only disparity coordinates and scalar evidence, repeatedly revalidates them using the current stereo pair, and allows ordering reversal before a single disparity reaches the decoder. This is narrower and more convincing than Round 1.

The remaining novelty risk is empirical rather than terminological. If the gain depends on SST, the final PPMStereo MAP atom, or the downstream temporal decoder, the paper will still read as an engineering variant of temporal cost aggregation.

## 5. Feasibility — 5.5/10

### Strength

Gate 0 is small enough to run: feature extraction, row-streamed epipolar correlation, NMS, four coordinates, and offline oracle evaluation. It avoids training and large new modules.

### Specific weakness

- The script has not been shown to reproduce the PPMStereo headline from the same invocation.
- The cached prediction interface permits checkpoint/config/frame mismatches.
- Applying SST at stride 4 or 8 can be far more expensive than its trained 1/16 use and may exceed the intended memory/runtime budget.
- The downstream `flow_init` path has not been demonstrated to work in the released PPMStereo code.
- The current environment used for this review did not expose the required Torch runtime, so no end-to-end execution result is available; this review does not assume the script has run successfully.

### Concrete method-level fix

Run PPMStereo baseline inference inside the probe using the already loaded checkpoint and the exact same resized/padded tensor. Preserve original frame indices. Assert that the prediction count equals T and the shape equals the target shape after the same native rescaling. This removes the external prediction root and its provenance ambiguity.

Benchmark only the exact feature modes likely to survive into the method. Do not spend four GPUs on invalid/OOD applications of SST.

### Priority

**P0 before running Gate 0 at scale.**

## 6. Validation Focus — 4.5/10

### Specific weakness

The intended Gate 0 question is correct—does the exact sparse state have enough support to beat the strongest backbone?—but the present oracle and comparison are not yet decisive.

“Materially below” is not numeric. Because a top-K oracle is unattainable, a tiny improvement below PPMStereo is not enough to justify a learned filter. The script also reports no score-ranked top-1 prediction, no rank of the closest-GT atom, and no wrong-MAP/correct-alternative rate. `alternative_beats_map` counts any improvement greater than `1e-6`, including immaterial subpixel differences; it is not a wrong-basin diagnostic.

Representation selection and Gate 1 evaluation are not explicitly separated. If all datasets1--7 clips choose stride/SST and the same clips later validate the mechanism, the reported mechanism gate is development-set reuse rather than held evidence. This is permitted by the user protocol but weaker scientifically.

### Concrete method-level fix

Pre-register two internal cohorts within datasets1--7: one for Gate 0 representation selection and one disjoint cohort for Gate 1 mechanism validation. This is not a new train/test protocol; it is internal protection against selecting and validating on identical clips.

Gate 0 should report:

- score-ranked top-1 EPE/Bad2;
- correlation-only K=4 oracle EPE/Bad2;
- recall within 1/2/4 px;
- fraction with top-1 error `>2 px` and K=4 oracle error `<=2 px`;
- fraction where an alternative improves the baseline by at least 1 px;
- latency and memory.

Set a numeric promotion threshold before running. A reasonable strict gate would require substantial oracle EPE headroom, not merely a positive difference, plus a nontrivial wrong-top1/correct-alternative population. The exact percentages should be preregistered by the local experiment owner rather than chosen after results are seen.

### Priority

**P0.**

## 7. Venue Readiness — 4.5/10

### Specific weakness

The narrative and mechanism are now paper-shaped, but there are no valid Gate 0 results, no demonstrated causal transition, no tested PPMStereo integration, and no basin-reversal evidence. The current artifact cannot yet support a method claim.

### Concrete method-level fix

Venue readiness requires:

1. corrected correlation-only Gate 0 with matched baseline inference;
2. a fixed causal observation path;
3. a tested initializer integration;
4. full K=4 beating K=1/reset/shuffled controls;
5. basin reversals explaining a material fraction of the EPE/Bad2 gain;
6. runtime and memory consistent with the declared deployment objective;
7. final datasets8--9 evaluation only after all datasets1--7 development is frozen.

### Priority

**P0 overall.**

## Gate 0 code audit

### What is conceptually correct

- Ground truth is used only after candidates are generated.
- The intended oracle is the per-pixel minimum absolute error over K retained candidates.
- The sign convention `d = x_left - x_right` is correct for rectified positive disparity.
- The three-point parabolic offset formula is correct for an interior, finite, strictly concave local maximum.
- Inside the current script, baseline and oracle errors are indexed by the same `valid` array.
- Native disparity scaling by `native_width / feature_width` is conceptually correct.
- Recall at 1/2/4 px is a useful support diagnostic.

These positives make the script a sound starting skeleton, not a valid completed gate.

### Blocking issue A: oracle validity

`topk` is applied even where fewer than K finite local maxima exist. Invalid slots have value `-inf` but still receive finite disparity coordinates from their indices. The oracle uses coordinates only and discards `weights`, so an unsupported slot can participate in the minimum. This is especially dangerous for invalid indices outside the configured maximum disparity: they can accidentally approximate a large target disparity and artificially improve the oracle.

Equality-based max-pooling also marks every point on a plateau as a local maximum, allowing several adjacent bins from one plateau to consume K slots. They are not four distinct modes.

Required repair:

- return a `candidate_valid` tensor;
- exclude every non-finite peak from the oracle;
- perform deterministic sequential NMS with a fixed minimum disparity separation;
- report the number of valid distinct modes per pixel;
- if fewer than K modes exist, keep invalid slots masked rather than inventing coordinates.

### Blocking issue B: subpixel peak fitting

The interior parabolic formula is correct, but the implementation clamps neighbor indices at image boundaries. A peak at the first or last right-image column can therefore be fitted using the center value twice and extrapolated by half a bin outside the valid domain. Peaks adjacent to the epipolar/max-disparity boundary can include `-inf` neighbors. Near-flat or non-concave triples are forced through a negative denominator by `clamp_max(-1e-6)`.

Required repair:

- fit only when the center and both distinct neighbors are finite and valid;
- require `1 <= index < W-1` and strictly negative curvature below a fixed epsilon;
- otherwise use zero offset;
- clamp the resulting disparity to the declared valid range;
- compute the fitted vertex score if it will later initialize evidence;
- add synthetic tests for a known parabola, a boundary peak, a flat plateau, a max-disparity boundary, and fewer-than-K valid modes.

### Blocking issue C: same-pixel PPMStereo fairness

The current oracle and baseline share one mask inside the function, but they do not yet reproduce the official PPMStereo comparison:

- The standard SCARED evaluator also requires `prediction > 0`; the probe does not.
- The probe concatenates all valid pixels across frames before averaging, while the standard evaluator averages per-frame metrics.
- Probe inputs use OpenCV `INTER_AREA`; the PPMStereo prediction script uses `INTER_LINEAR`.
- `prediction_root` can come from a different checkpoint, input height, window size, iteration count, or code revision.
- There is no prediction-shape assertion or frame-index manifest.
- Upstream PPMStereo's sliding-window wrapper has version-sensitive trimming behavior, so renumbered cached files cannot be assumed to map one-to-one to the T input frames without provenance.

Required repair:

- generate the baseline in the same process from the same loaded model and tensor;
- use exactly one resize/pad/unpad/rescale path for features and baseline;
- preserve and assert original frame indices;
- use `valid = finite(target) & (target > 0) & finite(prediction) & (prediction > 0)` for both;
- calculate per-frame metrics and then the same clip-level aggregation used for the baseline headline;
- record checkpoint identity, inference iterations, window policy, input size, disparity range, and frame IDs in the output JSON.

### Blocking issue D: prediction-mode oracle is circular

With `--include_prediction_mode`, one K slot is the final PPMStereo prediction. The oracle is then guaranteed to be no worse than PPMStereo. This option can quantify complementarity, but it cannot pass Gate 0 for CSEA because that final prediction is unavailable when CSEA must initialize the PPMStereo decoder.

Keep two separately named reports:

- `csea_support_oracle_k4`: four correlation modes only; promotable;
- `posthoc_ppm_plus_k3_oracle`: final PPMStereo MAP plus three alternatives; diagnostic only.

The second must never be used in a promotion criterion or described as the proposed state.

### Blocking issue E: feature-path and causality mismatch

The official PPMStereo source applies SST to 1/16 features. The current probe applies it after arbitrary pooling at 1/4, 1/8, or 1/16. The 1/8-SST and 1/4-SST variants are therefore new out-of-distribution feature transforms, not PPMStereo's native multiscale evidence.

Moreover, SST includes full temporal attention without a causal mask. A strong oracle from SST can be caused by existing temporal aggregation, including future frames. It does not validate the proposed causal observation model.

The primary Gate 0 must use current-pair framewise features. If the project retains an SST diagnostic, it must be labeled noncausal and cannot establish the CSEA causal claim.

### Can Gate 0 support the later mechanism?

Only as a necessary support test, after the repairs above. Even a perfect candidate oracle does not show that a causal, GT-free update can identify the correct candidate. To support Gate 1, add a Gate 0b transition diagnostic:

1. Generate exact correlation-only K=4 candidates with current-pair features.
2. Transport them with the exact fixed, GT-free feature correspondence intended for Gate 1.
3. Measure correct-mode survival over one and several causal steps.
4. Report the wrong-top1/correct-alternative population before and after transport.
5. Stop if correct alternatives are not persistent or if current/accumulated evidence cannot alter their rank.

This remains zero-training and directly tests whether the headroom is temporally usable rather than merely an unattainable per-frame oracle.

## Strongest temporal-cost-aggregation attack

> CSEA is a hand-crafted sparse preinitializer inserted between PPMStereo's existing temporal feature encoder and temporal memory decoder. Its “posterior” weights are unnormalized cosine scores, and the final PPMStereo output can even be inserted as an atom. Thus both temporal information and predictive power can bypass the sparse state; the method is ordinary temporal cost aggregation with top-K compression and Bayesian terminology.

This attack wins if the selected Gate 0 representation uses full-clip SST, if the PPMStereo MAP atom is needed, if raw cosine accumulation suffices without a calibrated observation model, or if K=1/reset controls match full CSEA.

## Strongest defensible rebuttal

The rebuttal becomes credible only under the following implementation:

> CSEA receives only current-pair stereo features. Its sole historical state consists of K disparity coordinates and normalized scalar masses. It transports those coordinates causally, updates their masses with a normalized current-pair observation likelihood, merges only probability mass at nearby disparities, and passes one resolved disparity to a decoder shared by every control. No historical feature tensor, final-model prediction, or future frame enters the state. Full K=4 reverses incorrect mode ordering and improves EPE/Bad2 where K=1, reset, and shuffled-history controls remain in the wrong basin.

Verified basin reversals—not naming, oracle support, or temporal smoothness—are the decisive evidence.

## Simplification Opportunities

1. Remove `--include_prediction_mode` from the promotable path.
2. Replace the four arbitrary stride/SST probes with two exact candidates: framewise stride 8 and official stride 16 SST as a noncausal diagnostic.
3. Use correlation-only K=4, top-1, and K=1/reset controls; do not add more losses or modules.
4. Generate the baseline inside Gate 0 rather than maintaining a prediction cache interface.
5. Keep the first transition shared across K; add candidate-specific transition only after mode-survival evidence.

## Modernization Opportunities

1. Use normalized energy filtering (`log_softmax(score / tau)`) and distinguish energy from calibrated probability.
2. Assign basin mass rather than peak height if the paper claims mass-conserving compression.
3. Vectorize or chunk epipolar correlation over rows and disparities with an explicit latency budget.
4. Store candidate-valid masks and mode identity through transport, merge, and pruning.
5. Report a results-to-claims matrix: support only, usable causal transport, basin reversal, and final accuracy are separate evidence levels.

## Drift Warning

- **Causality drift:** full-clip SST and the unchanged PPMStereo decoder are noncausal while the method is named CSEA.
- **Mechanism drift:** inserting final PPMStereo MAP as an atom changes a coarse prior into a circular two-pass fusion system.
- **Probability drift:** cosine energies are described as log likelihood and point scores as probability mass without normalization.
- **Validation drift:** a top-K oracle is being treated as if it proves that temporal evidence can select the correct mode.

RGB-only input fidelity and the datasets1--7 / datasets8--9 protocol remain intact.

## Verdict

**REVISE**

The refinement has a viable core contribution and no longer requires a conceptual restart. But Gate 0 is not yet trustworthy: its promotable oracle must use exact causal features, valid distinct modes, safe subpixel fitting, same-run PPMStereo predictions, identical masks/aggregation, and correlation-only K=4. After those repairs, Gate 0b must test whether correct alternatives survive the exact causal transport. No Gate 1 training should begin before both gates pass.
