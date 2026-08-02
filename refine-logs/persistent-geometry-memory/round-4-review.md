# Round 4 Strict Review: Reversible Geometry Commitment

## Overall assessment

The pivot is scientifically honest and evidence-driven. The corrected,
same-run, correlation-only Gate 0 fails decisively on all datasets6--7 clips:
PPMStereo obtains 1.85444 EPE / 20.9633% Bad2, whereas the K=4
correlation-only oracle obtains 3.56547 / 42.6825%, with only 2.42%
wrong-top1/correct-alternative pixels. Closing CSEA before training is the
correct decision. This negative result must remain in the paper trail; it is
stronger research practice than tuning the gate until it passes.

The positive MAP+3 result supports only a narrower feasibility question. The
1.34376 oracle versus the 1.79680 cached MAP says that useful alternatives
sometimes coexist with a strong completed prediction. Because the oracle sees
GT and always retains the anchor, it cannot regress and is unattainable. It is
not evidence that the alternatives are identifiable from RGB-video evidence,
that temporal messages help identify them, or that the resulting method beats
PPMStereo. The refinement correctly does not claim otherwise.

As currently specified, RGC is still a **post-decoder temporal conditional
random field / candidate selector**. Calling its labels “commitments” and its
edges “geometry” does not by itself create a new mechanism. Sparse disparity
labels plus learned message passing already have a direct top-venue precedent
in [Neural Markov Random Field for Stereo Matching
(CVPR 2024)](https://openaccess.thecvf.com/content/CVPR2024/html/Guan_Neural_Markov_Random_Field_for_Stereo_Matching_CVPR_2024_paper.html),
and a learned plugin that post-processes a frozen stereo model through temporal
alignment/fusion is already represented by [BiDAStabilizer / BiDAStereo
(ECCV 2024)](https://arxiv.org/abs/2409.20283). The proposal's current graph is
close to the combination “NMRF candidate labels and message passing, moved to
time, after a frozen video backbone.” Sum-product/min-sum on a K-state chain is
standard structured inference, not a contribution by itself.

There is nevertheless a testable, potentially defensible novelty boundary:
**asymmetric, anchor-preserving temporal inference that reopens a completed
video-stereo decision through explicit stereo counterfactuals, with the correct
switch demonstrably caused by geometry-indexed messages.** To reach that
boundary, the trainable graph must be more restricted than a generic temporal
selector, and the evidence must expose message-caused score reversals rather
than merely final error reduction.

The immediate decision is therefore:

- **GO** for one bounded seed-0 pilot consisting of a corrected same-forward
  anchor+3 cache and the minimal restricted structured selector below.
- **NO-GO** for a generic GRU/Transformer/postnet, a local refinement head,
  PPMStereo unfreezing, datasets8--9 access, or paper-level claims.

Verdict: **REVISE — 6.1/10.** The score falls from Round 3 not because the
negative experiment is bad research, but because it invalidates the former
mechanism and resets method maturity. The new hypothesis deserves a cheap
falsification pilot; it is not yet a top-conference contribution.

The authoritative protocol remains datasets1--7 for development/training and
datasets8--9 as the unique untouched final test.

## Weighted score

| Dimension | Weight | Score | Weighted contribution |
|---|---:|---:|---:|
| Problem Fidelity | 15% | 7.5/10 | 1.125 |
| Method Specificity | 25% | 6.0/10 | 1.500 |
| Contribution Quality | 25% | 5.0/10 | 1.250 |
| Frontier Leverage | 15% | 6.0/10 | 0.900 |
| Feasibility | 10% | 7.0/10 | 0.700 |
| Validation Focus | 5% | 8.0/10 | 0.400 |
| Venue Readiness | 5% | 4.0/10 | 0.200 |
| **Weighted overall** | **100%** |  | **6.075/10 = 6.1/10** |

## 1. Problem Fidelity — 7.5/10

RGC keeps the deployed input within scope: rectified stereo RGB video and a
single PPMStereo backbone. It does not introduce pose, calibration, external
flow, monocular depth, or a second prediction model. The asymmetric state is
also faithful to the evidence: the strong pretrained MAP should normally be
kept, while weak raw modes should be considered only as counterfactuals.

Two fidelity qualifications are necessary.

First, RGC is unavoidably post-decoder. That is not automatically invalid, but
it conflicts with the old narrative that the missing operation is inference
“before hypothesis collapse.” The correlation-only experiment has refuted that
specific route. `PROBLEM_ANCHOR.md` and `literature-review.md` must be updated so
the paper does not simultaneously claim pre-collapse memory while implementing
post-collapse correction.

Second, bidirectional messages use future frames and add window latency on top
of an already clipwise PPMStereo backbone. The method may be suitable for
fixed-window video inference, but it cannot be described as online or causal.
For a real-time surgical claim, report end-to-end FPS and look-ahead latency;
include a forward-only variant if streaming latency matters.

Concrete fix: re-anchor the problem as selective reopening of rare wrong
decisions made by a strong video backbone. State explicitly that RGC is a
post-decoder structured correction layer and that its novelty, if supported,
lies in the restricted hypothesis graph and verified reversals—not in avoiding
post-processing.

Priority: **P0 narrative correction; P1 causal/latency variant.**

## 2. Method Specificity — 6.0/10

### Specific weakness

The lattice is clear, but the trainable computation is not. “Learned or fixed”
anchor prior, “normalized” observation, “compatibility,” and “sum-product or
min-sum” leave multiple materially different methods. The proposal does not
define the training target, loss, correspondence operator, candidate validity
through time, full-resolution output, or whether raw backbone features enter
the potential networks.

The largest geometric gap is the proposed left-only correspondence. Tracking a
left pixel identifies where a surface point moves in the next left frame, but
it does not transport its disparity. Under camera or tissue motion, disparity
changes with depth. A geometry-predicted next disparity requires tracking both
the left coordinate `x_L` and the candidate-implied right coordinate
`x_R = x_L - d`, then forming `d' = x'_L - x'_R`. If only the left track is
used, the edge is a learned temporal smoothness/compatibility term, not a
transported geometric hypothesis.

The current permission for node/transition potentials to be learned is also a
loophole. If they consume dense PPMStereo decoder features, hidden states, or an
unrestricted temporal embedding, they can implement an ordinary confidence
gate or temporal fusion network while the K-state lattice becomes decorative.

### Minimum acceptable training graph

The first pilot should freeze and stop-gradient every quantity left of the two
small potential functions:

```text
one frozen PPMStereo forward
    -> d_map, frozen stereo features, frozen left/right video features
    -> frozen anchor-separated NMS -> {d_map, d_cf1, d_cf2, d_cf3}, validity
    -> frozen left+right temporal correspondences for each candidate
    -> candidate-indexed unary o_theta(t,x,k)
       + candidate-pair transition psi_phi(t,x,j,k)
    -> exact chain sum-product in log space
    -> discrete argmax candidate (no blend, residual, or refinement head)
```

For node `(t,x,k)`, allow only explicit scalar observables such as:

- anchor indicator;
- current-pair energy or basin mass at `d_k`;
- energy margin to the best current candidate;
- distance from `d_map`;
- candidate validity.

Use a global anchor bias and a very small shared scalar calibrator. Do not pass a
dense decoder token to the unary.

For edge `(j,k)` between adjacent frames, candidate `d_tj` implies the right
coordinate `x_R = x_L - d_tj`. Match `x_L` in left features and `x_R` in right
features to the next frame using the frozen internal feature maps. The two
tracks predict `d_transport = x'_L - x'_R`. Allow the transition to see only
explicit scalars such as `|d_(t+1,k) - d_transport|`, left/right match scores,
cycle error, and validity. A monotone robust kernel or tiny shared MLP is enough.
If right-video correspondence is intentionally excluded, rename the term
“temporal candidate compatibility” and do not claim geometric disparity
transport.

Choose **sum-product** for the first experiment, implement exact log-space
forward/backward recursions on the K=4 chain, and train with structured NLL.
Define the supervised label conservatively:

- keep label 0 (anchor) unless a valid counterfactual improves GT error by a
  fixed material margin, e.g. at least 1 px;
- otherwise label the best valid counterfactual.

GT is used only to form training labels and evaluation events. At inference,
selection must depend only on the frozen observables and messages. Do not use a
soft disparity expectation: the output must equal one explicit candidate for
the mechanism gate.

### Priority

**P0 before implementation.** Without these restrictions, a positive result is
not attributable to RGC.

## 3. Contribution Quality — 5.0/10

### Specific weakness

Today the method is more accurately described as an anchored temporal CRF than
as a new stereo mechanism. Each ingredient already exists in close form:

- per-pixel disparity candidate sets and learned message passing: Neural MRF;
- frozen-model temporal post-processing through alignment/fusion:
  BiDAStabilizer;
- temporal disparity/state propagation and refinement: CODD, TC-Stereo,
  Stereo Matching in Time, and current video-stereo backbones;
- exact sum-product/min-sum inference on a chain: standard graphical models.

The anchor+3 asymmetry is sensible, but a sensible label construction is not
enough for a top-venue mechanism claim. The oracle headroom also becomes easier
as K grows, as shown by K=8 improving over K=4. This is expected set coverage,
not evidence of reversibility.

### Concrete method-level fix

Make the contribution the **restricted intervention**, not the generic graph:

> A strong video-stereo output is retained as a default state; only explicit
> epipolar alternatives may challenge it, and only candidate-indexed
> stereo-temporal consistency messages may overturn it.

Then prove this intervention is necessary. Full RGC must beat:

1. anchor PPMStereo;
2. K=4 node-only per-frame selection using the same unaries;
3. the identical RGC with correspondence edges shuffled across time;
4. a parameter-matched generic temporal postnet/selector using the same cached
   inputs but no explicit candidate-pair geometry.

`K=1` is nearly redundant with anchor-only when no refinement head is allowed.
Keep it only if it tests an actual temporal confidence state; otherwise spend
the control budget on the stronger parameter-matched postnet.

Priority: **P0.** If full RGC does not beat node-only and shuffled-edge controls,
it is a per-frame correction gate. If it does not beat the matched postnet, it
is temporal fusion with a more elaborate description.

## 4. Frontier Leverage — 6.0/10

### Specific weakness

Freezing the strongest available backbone and learning only the missing
decision layer is good frontier leverage. However, the focused literature file
does not include the closest structured-inference prior, Neural MRF, and its
operational-gap paragraph still claims that learned inference is needed before
hypothesis collapse. Both are now central errors after the pivot.

Neural MRF is particularly important because it already uses a sparse candidate
disparity label set and data-driven message passing. BiDAStabilizer is important
because it already frames temporal post-processing of frozen stereo outputs as
a plugin network. A top-conference reviewer can derive the current RGC sketch
by composing those two precedents.

### Concrete method-level fix

Update the related-work boundary before coding the full method. The paper must
state and test three differences:

- **asymmetry:** one completed video-MAP anchor versus counterfactual labels,
  rather than a symmetric per-frame proposal set;
- **temporal candidate geometry:** edges compare candidate-specific transported
  stereo correspondences, rather than generic spatial label messages or fused
  disparity maps;
- **intervention evidence:** the paper directly measures when messages reverse
  the anchor/counterfactual ordering and whether that reversal repairs a wrong
  commitment.

Priority: **P0 for novelty positioning.** A literature claim that “none does
candidate message passing” is no longer defensible.

## 5. Feasibility — 7.0/10

The restricted pilot is feasible. K=4 exact chain inference is cheap relative
to PPMStereo, the backbone and candidate generator remain frozen, and cacheable
scalar observables make seed-0 training small. The proposal correctly postpones
both tail unfreezing and the refinement head.

The main risk is statistical rather than computational. Useful
counterfactuals are rare, and the correlation-only modes are weak globally. A
selector can improve oracle-recoverable pixels while harming the much larger
anchor-correct population. Class balancing can conceal that trade-off. Report
switch precision, harmful-switch rate, and the full unweighted frame/clip
metrics; do not optimize only a balanced reversal loss.

The current positive oracle also uses a 1.79680 cached MAP, whereas the audited
same-run Gate 0 baseline is 1.85444. The refinement acknowledges the need to
correct the cache. Before training, one PPMStereo invocation must produce the
anchor, reusable features, frame IDs, and candidate inputs. Confirm that the
cached anchor reproduces the same-run baseline and that counterfactuals are
separated from both the anchor and one another.

## 6. Validation Focus — 8.0/10

The strongest part of Round 4 is validation discipline. The preregistered Gate
0 failed, the route was stopped, and the positive post-decoder oracle was
labeled unattainable. Datasets8--9 were not used. This is exactly the right
reaction to negative evidence.

The RGC promotion rule still needs numeric mechanism terms. Final EPE/Bad2 and
DTCE are necessary but insufficient because a generic selector may improve
them. Report the following sets and decompositions on held-out development
clips:

- `recoverable`: anchor error >2 px and at least one valid CF error <=2 px;
- `beneficial_switch`: RGC changes anchor to such a correct CF;
- `harmful_switch`: anchor error <=2 px and RGC changes to an output >2 px;
- switch precision and recall over the recoverable set;
- per-frame and per-clip counts, not a pooled-pixel headline;
- realized oracle headroom
  `(EPE_anchor - EPE_RGC) / (EPE_anchor - EPE_anchor+CF_oracle)`;
- the EPE/Bad2 delta contributed by kept anchors, beneficial switches, harmful
  switches, and other switches.

### Minimum commitment-reversal certificate

A pixel counts as a mechanism-level reversal only when all of the following
hold:

1. PPMStereo anchor error is >2 px.
2. A candidate generated without GT is within 2 px.
3. Before temporal messages, the anchor score exceeds that candidate score:
   `Delta_node = score(anchor) - score(cf) > 0`.
4. After real correspondence messages, the margin changes sign:
   `Delta_full < 0`, and the discrete output selects that same CF.
5. Removing messages or shuffling the correspondence edges removes the correct
   switch.
6. The switch improves actual disparity error by a material amount; it is not a
   tie or subpixel relabeling.

This score-margin sign flip is the direct evidence that messages reopen a
commitment. A final prediction that happens to choose a better label is not
enough.

For the seed-0 pilot, preregister a stop/go threshold before training. A useful
strict gate is: both EPE and Bad2 improve over anchor and every control on the
held-out macro; DTCE does not regress; beneficial switches exceed harmful
switches with positive net Bad2 recovery on each held-out dataset; and full RGC
realizes a nontrivial fixed fraction of oracle headroom. If the local owner
wants a numeric headroom threshold, 20% is a reasonable pilot bar. Only after a
pass should the result be repeated over seeds and dataset-held-out folds.

## 7. Venue Readiness — 4.0/10

### Specific weakness

RGC has no implementation, no corrected same-forward candidate cache, no
learned-selector result, no reversal certificate, and no comparison with the
closest NMRF/post-processing alternatives. The full-system runtime and latency
are also unknown. The old central claim has failed, while the new one currently
rests on an oracle that cannot be executed.

### Concrete method-level fix

Produce one compact method figure and one results table only after the bounded
pilot passes. The figure must show that every trainable value is attached to an
explicit candidate node or candidate-pair edge. The table must contain anchor,
node-only, shuffled-edge, matched postnet, full RGC, and unattainable oracle,
plus the reversal decomposition. Do not add a refinement head until that table
already supports the structured-selector claim.

Priority: **P0 evidence gap.** The current material is suitable for an internal
research decision, not a submission.

## Latest probe and test audit

### Repairs that pass

- **Datasets8--9 lock:** lines 85--90 still reject every dataset ID above 7.
- **Input and CLI guards:** lines 103--109 and 370--379 reject non-divisible
  inputs and the reachable zero/negative settings identified in Round 3.
- **Subpixel energy sign:** line 213 now uses the correct subtraction.
- **Per-frame mechanism aggregation:** lines 337--356 average each statistic
  over frames instead of concatenating all pixels within a clip.
- **Timing:** lines 264--300 synchronize CUDA before stopping both timers.
- **Memory intervals:** baseline and proposal peaks/increments are reset and
  reported separately at lines 265--280 and 358--365.
- **Promotion decomposition:** lines 414--452 report thresholds, eligibility,
  and final promotion separately, and bind eligibility to K=4, fixed settings,
  and the exact ordered datasets6--7 manifest.
- **Synthetic tests:** all four tests in
  `evaluation/test_probe_ppm_sparse_posterior.py` passed in the LAS environment:
  `4 passed in 94.08s`. Pytest plugin autoload had to be disabled because an
  unrelated installed Hydra plugin is incompatible with Python 3.12; this is
  an environment issue, not a probe failure.

The four tests correctly cover an interior peak, an off-center parabola and
fitted value, a boundary peak, and unsupported top-K slots.

### Remaining probe issues

1. **The closed route can be reopened.** Lines 418--452 can still produce
   `Gate 0b causal mode survival` for a later eligible run, including
   `framewise_s8`. Round 3 now declares correlation-only CSEA scientifically
   closed. Preserve the measurements but mark this artifact
   `route_status: CLOSED_AFTER_PREREGISTERED_FAILURE` and never emit a next gate
   from exploratory reruns. Otherwise the evidence-driven stop is reversible
   in the wrong sense.
2. **Eligibility does not bind checkpoint/code identity.** The released
   checkpoint is recorded only as a path and byte size at lines 437--438, and
   `ppmstereo_root` is not part of eligibility. Since the route is closed, do
   not add elaborate provenance infrastructure; for the RGC cache, bind a
   single resolved released checkpoint and record the exact inference config.
3. **The probe is not an RGC cache builder.** It calls PPMStereo for the anchor
   and calls `fnet` again for correlation features. It does not produce an
   anchor-separated `{MAP+3}` lattice, candidate-pair temporal edges, or the
   “backbone runs once” reusable feature cache required by RGC. The four passing
   tests therefore validate the old extractor mathematics, not the proposed
   RGC graph.
4. **Test coverage is local.** There is no test for the frozen manifest,
   datasets8--9 rejection, per-frame aggregation, promotion closure, anchor
   separation, plateau collapse, or same-forward cache identity. Add only the
   RGC-critical tests when building the new cache; do not expand the retired
   Gate 0 test suite speculatively.

No unconditional default-path runtime failure was found in the repaired probe.

## Minimum implementation decision

Implement only these two artifacts now:

1. **Same-forward RGC cache builder.** One frozen PPMStereo run produces
   `d_map`, exact frame IDs, frozen left/right features, three valid
   anchor-separated correlation modes, their energies/validity, and fixed
   candidate-specific left/right temporal correspondence diagnostics. Reject
   datasets8--9. Verify the cached anchor reproduces the same-run baseline.
2. **Restricted K=4 chain selector.** Tiny candidate-indexed unaries and
   candidate-pair transitions, exact log-space sum-product, discrete output,
   frozen backbone/generator, no dense hidden token, no output residual, no
   refinement head.

Run seed 0 on a frozen internal datasets1--7 split. Stop the direction if full
RGC fails to beat node-only and shuffled-edge controls or if beneficial
message-caused reversals do not exceed harmful switches. Only a positive
mechanism result justifies a matched generic postnet control, repeated seeds,
or later tail unfreezing.

## Claims matrix

| Outcome | Allowed claim | Forbidden claim |
|---|---|---|
| Corrected MAP+3 oracle loses its headroom | Raw alternatives do not support post-decoder correction; stop RGC. | Any reversible-commitment method claim. |
| Node-only improves, full messages do not | Per-frame counterfactual selection can correct some PPMStereo errors. | Temporal geometry or commitment-reversal innovation. |
| Full equals shuffled edges or matched postnet | Temporal post-processing/fusion helps. | Geometry-indexed structured inference is necessary. |
| Full beats node-only and shuffled edges with verified margin sign flips, but not matched postnet | Explicit messages can cause reversals, but structured geometry has no demonstrated advantage over generic temporal fusion. | Top-venue RGC mechanism claim. |
| Full beats all controls, improves EPE/Bad2 without DTCE regression, and shows net beneficial certified reversals | RGC selectively reopens a strong stereo-video commitment using explicit candidate-indexed temporal geometry. | Broad posterior calibration, causal/online operation, or general endoscopic transfer without separate evidence. |

## Required revision order

1. Update the problem anchor and literature boundary; add Neural MRF and
   BiDAStabilizer as the two closest attacks.
2. Build and audit the same-forward MAP+3 cache. Do not rely on the 1.79680
   cached positive number as the final support estimate.
3. Freeze the exact restricted graph, loss, split, and numeric stop/go rule.
4. Run anchor, node-only, shuffled-edge, and full RGC at seed 0.
5. Inspect the commitment-reversal certificate and harmful-switch accounting.
6. Only after a pass, add the matched generic temporal postnet and repeated
   seeds/folds.
7. Only after mechanism confirmation, consider a local refinement head or
   low-learning-rate tail unfreezing.
8. Freeze all datasets1--7 choices, then evaluate datasets8--9 once.

## Verdict

**REVISE — 6.1/10; authorize only the bounded candidate-cache and restricted
selector pilot.**

RGC is currently a well-motivated structured post-processing hypothesis, not
yet a mechanism innovation. It becomes defensible only if its trainable graph
cannot hide generic temporal fusion and if real geometry-indexed messages are
shown to flip the anchor/counterfactual margin, recover wrong anchors, and beat
node-only, shuffled-edge, and matched temporal-postnet controls without harming
the dominant correct-anchor population.
