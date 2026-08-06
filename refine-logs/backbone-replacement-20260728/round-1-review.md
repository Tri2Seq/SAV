# Hostile Senior Review: Pretrained 4D Geometry Backbones for Endoscopic Stereo Video

## Summary

The Problem Anchor is strong: it targets a consequential bottleneck, demands a
large controlled gain, locks the test sets, and explicitly rejects
custom-module bloat. The proposed intervention is appropriately small.
However, the current proposal does not yet define a fair common feature
interface, cannot attribute any gain to a "temporal state family," and treats a
single-seed winner-selection exercise as stronger evidence than it is.

The most serious issue is not one seed by itself. It is selecting the best of
three heterogeneous backbones on three repeatedly used development clips, then
calling a longer run on the same clips a confirmation. That protocol is exposed
to winner's curse and supplies neither independent data confirmation nor
training-seed repeatability. It is defensible only as a screening gate.

A large gain is plausible but not especially likely under the current design.
The extracted tensors are depth-head bottlenecks, not descriptors trained for
left-right epipolar matching; the released downstream convolution is
initialized for the VDA channel basis; the new backbones are frozen,
domain-shifted, and given only 200 updates for SAV to adapt. A positive result
would be valuable, but a negative result would not establish that pretrained
4D state is unhelpful because the interface and adaptation contract are not
neutral.

## Assumptions Used in This Review

- d3k3/d4k3/d5k1 are excluded from the actual training split.
- The released SAV checkpoint includes a `depthnet.conv` already optimized for
  the VDA feature basis.
- The VGGT/StreamVGGT tensor is hooked after the 128-to-32 convolution and ReLU
  immediately before the final prediction convolution.
- CUT3R exposes a native 128-channel pre-prediction tensor, with no pretrained
  32-channel equivalent.
- The proposed 500-update run uses the same seed and the same three selection
  clips unless otherwise stated.

## Scorecard

| Dimension | Score | Weight | Weighted contribution |
|---|---:|---:|---:|
| Problem Fidelity | 8/10 | 15% | 1.20 |
| Method Specificity | 5/10 | 25% | 1.25 |
| Contribution Quality | 3/10 | 25% | 0.75 |
| Frontier Leverage | 7/10 | 15% | 1.05 |
| Feasibility | 5/10 | 10% | 0.50 |
| Validation Focus | 4/10 | 5% | 0.20 |
| Venue Readiness | 2/10 | 5% | 0.10 |
| **Overall** | **5.1/10** | **100%** | **5.05** |

## Principal Findings

1. **The claimed common interface is not common.** VDA-S supplies a 32-channel
   output from its small DPT path. VGGT and StreamVGGT supply a deeper
   32-channel activation inside their prediction head. CUT3R supplies 128
   channels, followed by an arbitrary adjacent-group mean. Equal channel count
   does not imply equal semantic stage, normalization, information capacity, or
   spatial contract. The CUT3R reduction is especially indefensible: adjacent
   channel indices have no known grouped semantics, and checking variance
   afterward does not make the projection fair.

2. **The current experiment cannot identify a state family.** VGGT,
   StreamVGGT, and CUT3R differ in architecture, size, training data, causal
   access, head design, preprocessing, resolution, precision, and feature
   basis. A three-way ranking cannot attribute an effect to global, cached, or
   persistent state. Ordered, repeated, and shuffled inputs also do not repair
   this. Frame repetition changes view diversity; temporal shuffling is not
   meaningful for a permutation-tolerant global multiview model; and shuffling
   a causal model changes both geometry and state history.

3. **The downstream initialization privileges VDA.** The existing 32-to-32
   stride-4 convolution was learned for VDA's channel basis. Reusing it
   unchanged gives the baseline an on-manifold initialization and gives every
   replacement an arbitrary channel remapping problem. This may make a positive
   result conservative, but it makes a negative result uninterpretable.
   Candidate-versus-VDA can be called an operational replacement comparison,
   not a clean representation comparison.

4. **The preprocessing and temporal contracts are underspecified.** SAV passes
   ImageNet-normalized tensors into `DepthExtractor`; VGGT/StreamVGGT expect
   images in their official range, while CUT3R uses a different transform.
   "Resize only to the patch multiple" is not equivalent to official inference:
   CUT3R's released DPT checkpoint is trained around its enumerated 512-scale
   resolutions, and VGGT's standard preprocessing is also materially different
   from a 192x320 crop rounded to a patch multiple. The proposal also does not
   state whether causal models reset state at every sample and independently
   for left and right. Failure to reset would leak across shuffled training
   clips.

5. **The BF16 claim is not uniformly official.** VGGT and StreamVGGT support
   BF16 autocast. CUT3R's official inference path disables autocast and runs
   critical prediction code in FP32. Forcing the entire CUT3R path into BF16 is
   a new implementation choice, not direct official reuse. Combined with custom
   CUDA dependencies and a native 512-scale path, its 40GB feasibility is not
   established by assertion.

6. **The pilot is a screen, not confirmation.** A 5% EPE threshold is smaller
   than seed-to-seed variation already observed in this project, including prior
   cases where a seed-0 gain reversed at seed 1. Matching the data order is
   useful but does not measure seed interaction. Selecting one of three
   candidates adds multiplicity. Extending the winner to 500 updates on the same
   clips is a durability check, not independent confirmation.

7. **The proposed contribution remains engineering.** The proposal correctly
   admits this, but then tries to recover a publishable claim through
   "state-family" language unsupported by the design. A large drop-in gain is a
   useful system result. It becomes mechanism-level evidence only if the same
   pretrained model, weights, hook, preprocessing, and downstream training are
   compared with its cross-frame state enabled versus natively disabled or
   reset, and the state change is linked to improved stereo candidate
   discrimination.

## Required Fixes for Dimensions Below 7

### Method Specificity: 5/10

**Weakness:** The exact tensor, preprocessing, precision, state-reset, spatial
remapping, checkpoint-loading, and temporal-access contracts are incomplete.
CUT3R's projection is arbitrary.

**Concrete method-level fix:** Pin one checkpoint and source commit; specify a
tensor contract `[B,T,32,H,W]`, value range, interpolation convention, valid
padding/crop mask, and exact hook module. Explicitly denormalize SAV inputs
before candidate-specific official preprocessing. Reset all cache/state per
five-frame sample and per stereo view. Selectively load the SAV checkpoint and
verify hashes for every unchanged core parameter. Drop CUT3R unless a released
pretrained 32-channel interface exists.

**Priority:** P0, before any training.

### Contribution Quality: 3/10

**Weakness:** A heterogeneous backbone bakeoff cannot establish which temporal
state primitive matters, and direct replacement is not a method contribution.

**Concrete method-level fix:** Choose one primary backbone and compare it
against a model-native state-disabled control using identical weights and
feature hook: singleton/per-frame aggregation for VGGT, cache reset for
StreamVGGT, or state reset for CUT3R. Link the state intervention to a
training-only epipolar diagnostic such as GT-centered candidate recall or
margin, then to end-to-end EPE. The defensible mechanism claim is "cross-frame
pretrained state improves epipolar candidate separability," not "this family
wins."

**Priority:** P0.

### Feasibility: 5/10

**Weakness:** CUT3R's arbitrary reduction, FP32 official path, custom kernels,
and resolution contract make it a separate integration project. Peak memory and
backward compatibility are unmeasured.

**Concrete method-level fix:** Remove CUT3R from the first pilot. Run one
end-to-end smoke test for VDA and the chosen candidate with official precision,
left/right sequential forwarding under `no_grad`, detached hooked features, SAV
backward, and exact peak-memory/throughput logging. Treat OOM as a result only
after this pinned implementation passes correctness tests.

**Priority:** P0.

### Validation Focus: 4/10

**Weakness:** Three-candidate selection on three clips followed by same-clip
continuation is not confirmation. There is no uncertainty estimate or
training-trajectory stability requirement.

**Concrete method-level fix:** Predeclare one primary candidate using only
training-clip interface diagnostics. Train on d1-d5 and reserve d6-d7 as
internal confirmation. Require the existing 200-step gate at the final
checkpoint, the same EPE direction at step 150, and a paired contiguous-block
bootstrap over evaluation frames, explicitly noting that it covers evaluation
uncertainty only. Evaluate the 500-step run on frozen d6-d7. Run additional
seeds only after this gate passes.

**Priority:** P0.

### Venue Readiness: 2/10

**Weakness:** There is no new algorithm and the proposed evidence does not
isolate a mechanism. A backbone swap, even a successful one, is not a
top-general-venue or doctoral-method contribution.

**Concrete method-level fix:** Treat this document as a feasibility stage.
Advance to a paper claim only if the winner survives a native
state-on/state-off comparison and the state-induced epipolar improvement
predicts the downstream gain. If only the full replacement improves, report it
honestly as an engineering/application result and do not add theory packaging.

**Priority:** P1 after a positive pilot.

## Recommended Four-GPU Pilot

Use the four GPUs for one controlled question:

1. VDA-S matched baseline.
2. One preregistered mature candidate with full cross-frame state.
3. The same candidate with native state disabled/reset per frame.
4. For a causal/persistent candidate, the same candidate with shuffled state
   history; for a global model, use a preregistered resolution or singleton-view
   control instead.

This design tests performance and a possible mechanism without model-family
confounding. It is scientifically defensible as a single-seed screening gate,
not as final evidence of repeatability.

## Simplification Opportunities

- Delete CUT3R from the initial pilot; the grouped-channel mean is the weakest
  and least mature interface.
- Replace the three-backbone tournament with one primary and one within-model
  state control.
- Delete the "common dense-feature interface" contribution claim unless all
  branches use genuinely pretrained equivalent interfaces.
- Do not gate on AbsRel and DTCE. Report them; keep EPE primary and Bad2/MAE as
  required directional checks.
- Do not add a learned projector, gate, fusion block, auxiliary loss, or
  theoretical wrapper to rescue a failed direct interface.
- Use a training-only non-degeneracy probe before training rather than three
  expensive held-set auditions.

## Modernization Opportunities

- Pin the current memory-fixed official VGGT implementation and exact
  checkpoint. If a current mature successor supersedes VGGT, substitute it
  before preregistration rather than adding a fourth candidate.
- Use official model-native cache/state reset mechanisms for ablation instead
  of synthetic "state family" proxies.
- Preserve official precision per model; uniform BF16 is not a virtue when it
  departs from the released inference path.
- Use a forward hook on the pinned pretrained head rather than forking or
  rewriting the DPT module, and unit-test that the hooked activation reproduces
  the unmodified final prediction.

## Drift Warning

**YELLOW: contribution drift is present.** The intervention remains faithful to
the accuracy Problem Anchor, but Claim 2 drifts from "obtain a large controlled
gain" into taxonomy of global, causal, and persistent state without an
isolating experiment. Remove the family-level claim until a same-model state
intervention supports it.

## Verdict

**RETHINK**

Preserve the Problem Anchor and the minimal replacement philosophy, but replace
the heterogeneous three-backbone bakeoff with one pinned mature backbone, a
native state-disabled control, an explicit interface contract, and an
internally reserved d6-d7 confirmation cohort. The current plan can screen
engineering options; it cannot yet support the proposed mechanism claim,
repeatability claim, or top-venue contribution.
