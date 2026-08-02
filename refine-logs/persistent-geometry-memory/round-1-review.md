# Raw Senior Review: EndoPGEV / Persistent Geometry Evidence Memory

## Overall assessment

The proposal identifies a real failure mode and preserves RGB-only inference, but the current realization is not ready for implementation or a top-venue claim. The central idea—maintaining a sparse multimodal disparity posterior through time—is potentially defensible. As written, however, PGEM is still an underspecified bundle of hypothesis proposal, deformable alignment, token memory, fusion, pruning, posterior decoding, updater injection, and masked training. A reviewer can reasonably reduce it to “K-slot temporal cost-feature memory with learned alignment.”

There are two blocking issues:

1. The method assumes SAV exposes a quarter-resolution disparity evidence distribution, but the implementation exposes local AAPC correlation around a single current flow and a clipwise 3D updater. There is no existing dense disparity axis from which to take K modes.
2. The cited IGEV oracle does not establish headroom over the actual strongest baseline. The proposal reports an IGEV top-8 oracle of 3.95 px, while the repository reports PPMStereo at 1.85569 EPE on datasets6–7. That oracle is therefore evidence of ambiguity inside a weak estimate, not evidence that PGEM can beat PPMStereo.

Protocol clarification: the reviewer initially assumed a datasets1–5 train / datasets6–7 selection rule. The now-authoritative project protocol explicitly permits datasets1–7 for training and internal development, with datasets8–9 as the sole untouched final test. This is a reviewer-protocol mismatch, not a proposal defect or required revision. The review below uses the authoritative datasets1–7 / datasets8–9 protocol.

The thesis should be retained, but the mechanism and experiment plan require substantial redesign.

## Weighted score

| Dimension | Weight | Score | Weighted contribution |
|---|---:|---:|---:|
| Problem Fidelity | 15% | 8.5/10 | 1.275 |
| Method Specificity | 25% | 4.0/10 | 1.000 |
| Contribution Quality | 25% | 5.0/10 | 1.250 |
| Frontier Leverage | 15% | 4.0/10 | 0.600 |
| Feasibility | 10% | 3.5/10 | 0.350 |
| Validation Focus | 5% | 5.5/10 | 0.275 |
| Venue Readiness | 5% | 3.5/10 | 0.175 |
| **Weighted overall** | **100%** |  | **4.925/10 ≈ 4.9/10** |

## 1. Problem Fidelity — 8.5/10

The deployed-input formulation is faithful: inference consumes only rectified left/right RGB video, with no calibration, pose, external optical flow, metadata, or external monocular depth prediction. Internal RGB-derived VDA features and learned offsets do not violate that requirement. The proposal also correctly locks datasets8–9 as the unique final test and avoids using a second inference model.

The remaining weakness is that the proposal does not preserve the real-time part of the research objective. K=8 candidate transport and rescoring at quarter resolution is likely to multiply the most expensive correlation work, while the existing SAV clipwise pipeline is already not established as real-time.

### Concrete method-level fix

Add an explicit latency and memory gate at the intended input resolution and hardware. Run the new state only at 1/16 resolution, construct candidates once per frame, and use K=4 for the first pilot. The mechanism cannot be promoted if it fails the runtime target, regardless of EPE.

### Priority

**P1.** RGB-only fidelity is strong; runtime fidelity must be restored before promotion.

## 2. Method Specificity — 4.0/10

### Specific weakness

The proposal is detailed at the conceptual level but not executable at the tensor-graph level.

The main mismatch is the candidate source. SAV’s AAPC is evaluated locally around the current flow at each recurrent iteration, then compressed by an MLP; it is not a dense `e_t(x,d)` volume. The current forward path queries one flow trajectory at 1/16, 1/8, and 1/4 resolution. “Take K modes from SAV’s existing quarter-resolution AAPC evidence” is therefore not defined. Evaluating AAPC separately for K=8 hypotheses would approximately multiply correlation cost and still would not explain how the initial modes are found.

The temporal recurrence is also ambiguous. SAV reshapes the full clip into a 3D tensor and updates all frames jointly; it does not expose a causal `M_{t-1} → M_t` interface. PGEM is described as a sequential filter, while its decoder is a simultaneous clipwise model. The processing order, boundary conditions, and training graph are unstated.

Other undefined elements include:

- Input channels and architecture of the deformable transport head.
- Whether offsets are shared across K or candidate-specific.
- Definition and dimensionality of `z_t^k`.
- How current evidence is evaluated at continuous transported disparities.
- The duplicate-merging kernel and disparity bandwidth.
- The exact “differentiable fixed-budget pruning” operator.
- Mode birth/death and out-of-bounds handling.
- Whether the posterior output is MAP, mean, or learned decoding.
- The updater injection location and tensor dimensions.
- The “proper calibration term.”
- Whether PGEM runs once per frame or once per SAV refinement iteration.

### Concrete method-level fix

Define a much smaller executable mechanism:

1. At 1/16 resolution only, construct one explicit 1D epipolar correlation volume over a fixed disparity range from the existing stereo feature maps.
2. Extract `K=4` local maxima per pixel. Use hard top-K; gradients need only flow through the selected scores and features.
3. Store only `(disparity, log_weight, reliability)`. Remove the unrestricted token `z`.
4. Predict one spatial displacement and disparity increment per candidate from adjacent left-image features.
5. Form a `2K` union of transported and current candidates, rescore every candidate with current stereo correlation, merge candidates within a fixed disparity radius by log-sum-exp, and retain K.
6. Collapse once to a posterior MAP or mean to initialize the existing decoder. Do not add an additional free-form evidence embedding in the first implementation.
7. Provide pseudocode with explicit shapes and a causal frame loop, even if the downstream SAV decoder still processes a fixed clip.

This makes the new object visibly a sparse posterior rather than a generic feature memory.

### Priority

**Blocking / P0.**

## 3. Contribution Quality — 5.0/10

### Specific weakness

“Persistent multimodal evidence” could be a genuine mechanism-level contribution, but the current formulation dilutes it.

The state contains disparity, score, and an unrestricted correlation token; a learned deformable module aligns it; another module fuses and prunes it; then a learned evidence embedding is injected into a generic updater. This allows the useful signal to travel entirely through `z` and the projection, making the disparity hypotheses decorative. In that case the method is functionally a K-slot feature memory.

GEM adds a second training mechanism before the first mechanism has been shown to work. It is also weakly motivated: a clean stop-gradient prediction can itself be in the wrong basin, and synthetic evidence removal does not necessarily represent real specularity or low texture. Direct ground-truth posterior supervision is already available.

The IGEV argument is overstated. IGEV does regress one initialization, but its geometry encoding volume is retained and repeatedly indexed during recurrent refinement; the volume is not literally discarded after classification. The more precise gap is that subsequent lookups are centered locally around a single disparity trajectory, so distant modes become inaccessible. That distinction matters for novelty.

### Concrete method-level fix

Make the entire paper about one state transition:

`q_t(d,x) ∝ p(I_t^L,I_t^R | d,x) Σ_k p(d,x | d_{t-1}^k,x_{t-1}) w_{t-1}^k`,

represented by K sparse atoms.

Every learned operation must map cleanly to either:

- transition/transport,
- current stereo likelihood,
- normalization/merging, or
- fixed-budget approximation.

Remove `z`, the free-form updater embedding, GEM, LoRA, and the calibration loss from the initial contribution. Add GEM only if the posterior filter works but a measured memory-usage diagnostic shows that training ignores history.

The decisive mechanistic controls should be:

- K=1 with identical compute/parameters.
- K=4 with temporal weights reset each frame.
- K=4 with transported disparities but shuffled historical scores.

If the full model does not beat these, the “preserved ambiguity” claim fails.

### Priority

**P0 for removing the feature-memory escape hatch; P1 for deleting GEM.**

## 4. Frontier Leverage — 4.0/10

### Specific weakness

The focused literature review is too narrow to support the claim that the operation is new.

Important omitted work includes:

- Parameterized Cost Volume, ICCV 2023, which explicitly represents each pixel’s disparity space as a multi-Gaussian distribution with learned weights, means, and variances.
- Temporally Consistent Stereo Matching, ECCV 2024, which addresses ill-posed regions through temporal disparity completion and fusion of current and previous refinement states.
- Stereo Matching in Time, WACV 2024, which unrolls cost aggregation over time and reuses warped disparity and hidden state.
- CODD, WACV 2023, which learns temporal alignment and fusion for stereo depth.

Relative to the four named methods:

- **IGEV-Stereo:** The difference is potentially clear only if PGEM preserves multiple explicit modes after initialization. “IGEV discards its volume” is inaccurate; IGEV retains the volume but queries it along a single evolving trajectory.
- **Stereo Any Video:** SAV already recomputes correlation at each refinement and aggregates across the full clip with a 3D GRU. PGEM is distinct only if the persistent object is a normalized candidate distribution, not a token embedding added to SAV features.
- **BiDAStereo:** BiDAStereo aligns neighboring features, constructs triple-frame costs, and recurrently propagates motion-aware state. Candidate-level disparity transport is distinguishable, but learned deformable transport by itself is not novel.
- **PPMStereo:** This is the most dangerous comparison. PPMStereo stores and selectively reads historical cost features. If PGEM retains `z` tokens and injects an evidence embedding, it can be characterized as PPMStereo with per-pixel K-slot storage and deformable lookup. The novelty requires restricting the state to an explicit posterior and proving that multimodality—not richer stored features—causes the gain.

The proposal also fails to leverage the strongest empirical backbone. The repository already identifies PPMStereo as the new accuracy backbone at 1.85569 EPE on datasets6–7. Building first on SAV while merely comparing against PPMStereo is strategically weak.

### Concrete method-level fix

Reframe PGEM as a **sparse temporal disparity posterior filter**, explicitly contrasting it with:

- PCV’s per-frame multi-Gaussian posterior,
- TC-Stereo’s single completed disparity/state,
- SAV’s trajectory-centered clipwise refinement,
- BiDA’s aligned feature/cost aggregation, and
- PPM’s frame-level cost-feature memory.

Either attach the filter to PPMStereo, or first prove that the same candidate posterior has enough oracle headroom to beat PPMStereo. Do not proceed based on IGEV-only oracle headroom.

### Priority

**Blocking novelty issue / P0.**

## 5. Feasibility — 3.5/10

### Specific weakness

The stated 8–16 A100-hour pilot is not credible for the described system.

At quarter resolution, K=8 requires candidate generation, transport, correlation rescoring, merge/prune, and recurrent integration for every pixel and frame. The current AAPC implementation is already a substantial local patch correlation calculation around one flow. Repeating it for eight candidates risks roughly K-fold correlation cost and memory. An unrestricted token per mode further increases sequence memory.

The proposed module must also be trained from scratch on scarce SCARED data while the base is frozen. There is no explanation for why the transport head will learn reliable nonrigid correspondence, disocclusion reliability, and disparity dynamics from the available endoscopic clips.

The coarse-to-fine interaction is unresolved. A K-state at 1/4 is introduced after SAV has already committed at 1/16 and 1/8. Conversely, if PGEM replaces the initialization, it must exist before the coarse recurrent stages.

### Concrete method-level fix

- Run PGEM only at 1/16 initially.
- Use K=4.
- Construct the candidate volume once per frame, not once per recurrent iteration.
- Use scalar weights rather than tokens.
- Collapse PGEM to the 1/16 SAV initializer and leave 1/8 and 1/4 unchanged.
- Measure latency and peak memory before any long training.
- Pretrain the transition/filter on an existing synthetic stereo-video dataset only if the frozen SCARED pilot cannot learn transport; do not add synthetic pretraining speculatively.
- Replace the GPU-hour estimate with a measured forward/backward benchmark from a tensor-shape-complete prototype.

### Priority

**P0 before allocating training compute.**

## 6. Validation Focus — 5.5/10

### Specific weakness

The proposal calls its evaluation minimal, but it includes six baselines, six mechanism ablations, seven held-dataset folds, six or more metrics, a corruption analysis, calibration analysis, runtime, memory, and a final test. This is too broad before the core support assumption is verified.

The first gate is also wrong. The reported IGEV oracle improves 5.84 to 3.95 EPE, but this remains far worse than the repository’s 1.85569-EPE PPMStereo result. It does not demonstrate recoverable candidate support capable of satisfying the stated strongest-baseline gate.

“Adding SAV hypotheses lowers the oracle further” is not quantified, so it cannot support a promotion decision.

### Concrete method-level fix

Use a three-step validation package:

1. **Zero-training support gate on held development clips within datasets1–7:** Build the exact proposed candidate set from the intended inference backbone. Report top-K recall within 1/2 px and oracle EPE on the same valid pixels as PPMStereo. Kill the direction unless it provides substantial headroom below PPMStereo—not merely below IGEV MAP.
2. **One seed-0 mechanism pilot:** Train on a preregistered subset/fold of datasets1–7 and evaluate on disjoint held clips or held datasets within 1–7. Evaluate full K=4 PGEM, K=1, and K=4 with temporal evidence reset. Primary endpoints: EPE, Bad2, DTCE, and latency. Mode recall is the sole mechanism diagnostic.
3. **Frozen final evaluation:** Once architecture, K, loss, schedule, and checkpoint selection are complete using datasets1–7, fit or select under that frozen protocol and evaluate datasets8–9 once.

Remove Bad1, optional confidence calibration, output fusion, DEFOM, identity transport, feature memory, and GEM ablations from the first gate. Add them only to answer a concrete surviving reviewer concern.

### Priority

**P1, after the candidate representation is fixed.**

## 7. Venue Readiness — 3.5/10

### Specific weakness

The proposal currently has no pilot result for the proposed mechanism, no complete nearest-neighbor literature comparison, no exact computational graph, no realistic complexity analysis, and no evidence of headroom over the strongest baseline. The paper claim therefore rests on an appealing narrative rather than a validated causal mechanism.

The title and component naming are ahead of the evidence. “Persistent Geometry Evidence” sounds mechanism-specific, but the implementation could collapse to standard aligned feature memory. A top-venue reviewer will focus on that ambiguity.

### Concrete method-level fix

Venue readiness requires all of the following before paper drafting:

- Tensor-shape-complete algorithm and runtime profile.
- Exact datasets1–7 development protocol and untouched datasets8–9 test.
- Candidate-support oracle below the PPMStereo baseline.
- Full model beating PPMStereo and matched K=1/reset controls on held datasets1–7 development clips.
- A novelty section addressing PCV, TC-Stereo, Stereo Matching in Time, CODD, SAV, BiDA, and PPM.
- Removal of GEM unless it independently and consistently improves the mechanism result.
- One falsifiable claim: temporally accumulated multimodal stereo likelihood resolves false basins better than any single-hypothesis state.

### Priority

**P0 overall.**

## Simplification Opportunities

1. Delete GEM from the initial proposal.
2. Delete `z_t^k`; keep only disparities and scalar log weights.
3. Remove the learned evidence embedding into SAV. Use the filtered posterior only for coarse initialization.
4. Use one scale, K=4, and one candidate-volume construction per frame.
5. Use hard top-K and fixed-radius log-sum-exp merging instead of unspecified differentiable pruning.
6. Remove optional IGEV teaching, LoRA, and confidence calibration from the first pilot.
7. Replace six ablations with K=1 and temporal-reset controls.
8. Use a single preregistered seed-0 causal split within datasets1–7 before broader held-dataset confirmation.

## Modernization Opportunities

1. Base the representation on a sparse mixture formulation comparable to Parameterized Cost Volume, but make temporal transport and likelihood accumulation the new operation.
2. Treat the state update explicitly as approximate Bayesian filtering, with a transition likelihood, stereo observation likelihood, normalization, and controlled mode birth/death.
3. Use PPMStereo as the accuracy backbone or as the required oracle reference, not merely another baseline.
4. Use block-sparse candidate correlation at 1/16 resolution so runtime scales with K rather than with the full disparity range at high resolution.
5. Report calibration only through proper NLL/Brier-style diagnostics after the main mechanism succeeds; do not add a vague calibration loss early.
6. Consider bidirectional smoothing only after a causal filter succeeds. Mixing causal memory with SAV’s noncausal 3D aggregation in the first version obscures causality.

## Drift Warning

The proposal is drifting in two ways:

- **Objective drift:** the project target includes real-time metric stereo, but PGEM introduces an unbounded K-fold correlation cost without a latency gate.
- **Contribution drift:** the clean “persistent multimodal posterior” thesis is being diluted by deformable transport, correlation tokens, evidence embeddings, masked training, calibration loss, LoRA, and optional IGEV teaching.

The RGB-only inference requirement and datasets8–9 test lock are preserved. The main drift is architectural, not input-modal or protocol-related.

## Immediately implementable seed-0 causal minimum on datasets1–7

The smallest version that tests the actual claim is **Causal Sparse Evidence Accumulation (CSEA)**. It should not use learned deformable transport, tokens, differentiable pruning, GEM, or updater injection.

### State

At 1/16 resolution, retain K=4 scalar candidates per pixel:

`M_t(x) = {(d_t^k(x), l_t^k(x))}_{k=1}^4`,

where `d` is disparity and `l` is accumulated log evidence. This is the entire persistent state.

### Current proposals

For each frame, compute one coarse 1D epipolar correlation tensor from the already available left/right SAV stereo features. Use a preregistered maximum disparity and take the four non-maximum-suppressed local maxima along disparity. This is computed once per frame.

### Causal transport

For the first pilot, avoid a new transport network. Estimate a fixed local left-feature correspondence distribution between frames `t-1` and `t` from cosine similarity in a small spatial window, take its soft-argmax displacement, and warp all four previous candidates with the same spatial displacement. Keep disparity unchanged during transport. This uses only RGB-derived internal features, is causal, and has no extra model.

If identity/feature transport cannot retain candidate support, the learned transport version is not yet justified. If simple feature transport passes, a candidate-specific `delta_d` head can be the next—not first—intervention.

### Evidence update

For each pixel:

1. Union four transported candidates with four current candidates.
2. Rescore all eight using the current coarse epipolar correlation tensor with linear interpolation along disparity.
3. Update transported log weights as `l_previous + current_score`; initialize new candidates with `current_score`.
4. Merge candidates within one coarse disparity bin by log-sum-exp.
5. Hard top-K prune back to four.
6. Use the posterior MAP disparity as `flow_init` for the existing SAV decoder.

No posterior feature embedding is passed to SAV. This prevents the model from hiding a generic temporal representation outside the explicit hypotheses.

### Seed-0 causal validation

- Use only datasets1–7. Preregister one development split, for example train on datasets1–5 and evaluate datasets6–7 for the first seed-0 gate, or an equivalent dataset-held-out split if all seven are needed for training later. This is an experiment design choice, not a permanent protocol restriction.
- Never instantiate datasets8–9 during development.
- First run a zero-training oracle/support check for K=4 candidates on held development clips.
- If support passes, train only a tiny two-layer scalar emission calibration head, if necessary; keep all encoders and SAV decoder frozen.
- Compare: raw SAV, current-frame K=4 MAP, causal K=1 accumulation, causal K=4 with scores reset, and causal K=4 accumulation.
- Select only on EPE, Bad2, DTCE, and latency.
- Promotion requires full K=4 to beat both K=1 and reset controls and to show lower wrong-basin persistence, not merely smoother output.

This is implementable immediately because it needs one coarse epipolar volume, feature-window warping, top-K, scalar log-sum-exp, and the existing `flow_init` hook. It directly falsifies the contribution before building a large learned block.

## Strongest attack: “This is just another temporal cost aggregation method”

The attack is currently persuasive:

> PGEM stores correlation-derived tokens and scores, aligns them with a learned deformable operator, merges them with current correlations, and injects an embedding into a recurrent update. BiDAStereo already aligns neighboring costs/features, SAV already aggregates correlation features with a 3D recurrent unit, and PPMStereo already retains and adaptively reads historical cost features. Reindexing those features into K slots labeled by disparities does not create a new inference primitive. The K hypotheses may merely be attention anchors for conventional temporal cost aggregation, especially because the unrestricted token `z` and learned updater projection can carry all useful information. Without proving that two or more modes remain simultaneously alive and later reverse the winning basin, the method is renamed memory/fusion.

This attack becomes fatal if any of the following occurs:

- Removing `z` destroys the gain.
- K=1 matches K>1.
- Resetting historical weights matches accumulated weights.
- Posterior MAP initialization alone matches the full evidence embedding.
- Gains appear only in DTCE, not spatial EPE/Bad2.
- Candidate oracle headroom is below the strongest baseline.
- Wrong-basin recovery cannot be observed at pixels where the previous MAP was wrong but a non-MAP mode was correct.

## Strongest defensible rebuttal

The rebuttal is valid only after simplifying and validating the method:

> Existing temporal cost aggregation transports unconstrained feature/cost tensors and lets a decoder implicitly decide what they mean. PGEM instead transports a normalized, fixed-budget posterior support over an explicit physical variable—disparity. Each atom has a disparity coordinate and scalar probability mass; its transition changes image position and disparity, and its survival requires revalidation by the current stereo likelihood. The history cannot carry arbitrary appearance features. The distinguishing operation is delayed commitment: multiple mutually exclusive disparity modes coexist across frames, accumulated likelihood can reverse their ordering, and the final decoder receives only the resolved posterior estimate. K=1, score-reset, and shuffled-history controls isolate this operation while holding proposal, transport, decoder, and parameter count fixed.

The strongest empirical proof is an **actual basin reversal event**:

1. At frame `t-1`, the MAP mode is wrong and a lower-ranked mode is within the GT tolerance.
2. Both modes survive transport into frame `t`.
3. Current stereo evidence increases the previously lower-ranked mode’s accumulated posterior mass.
4. That mode becomes MAP and reduces EPE.
5. K=1 and score-reset controls remain in the wrong basin.

If the paper cannot show this causal chain quantitatively over held datasets1–7 clips, it should not claim a new geometry-evidence mechanism. It should be described honestly as temporal cost aggregation.

## Minimal decisive revision

The strongest revision would be:

> At 1/16 resolution, extract four stereo disparity modes from one explicit epipolar cost volume. Causally transport these scalar-weighted modes with RGB-derived feature correspondence, rescore them using the current stereo pair, merge by log-sum-exp, and retain four modes. Use the posterior MAP only to initialize the unchanged decoder. Develop and select entirely within datasets1–7; test datasets8–9 once.

Before training, require that this exact four-mode set has oracle EPE materially below PPMStereo on held datasets1–7 development clips. If it does not, stop.

Then compare only:

- no temporal filter,
- K=1 temporal filter,
- K=4 with historical scores reset,
- full K=4 persistent filter.

That is sufficient to decide whether the core scientific claim survives.

## Verdict

**RETHINK**

The high-level thesis is worth retaining, but the current proposal cannot be repaired through minor wording or extra ablations. The candidate source, temporal execution model, strongest-backbone strategy, and novelty boundary all require redesign. The most important next action is not training the full PGEM block; it is implementing the zero-training candidate-support gate against PPMStereo using the exact sparse candidate representation intended for inference.
