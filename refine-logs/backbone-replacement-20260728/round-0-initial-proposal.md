# Research Proposal: Pretrained 4D Geometry Backbones for Endoscopic Stereo Video

## Problem Anchor

- **Bottom-line problem:** Obtain a large, repeatable accuracy improvement for
  stereo endoscopic video depth estimation by exploiting pretrained video
  geometry models, with evidence strong enough for hostile doctoral review.
- **Must-solve bottleneck:** Stereo Any Video (SAV) currently uses the small
  Video Depth Anything (VDA-S) feature path as its monocular temporal prior.
  This prior may be substantially weaker than recent pretrained 3D/4D models
  with global or persistent temporal state.
- **Non-goals:** Do not construct a large custom module stack, claim novelty
  from renaming an existing backbone, tune on SCARED datasets 8/9, or use
  theory to excuse weak metrics.
- **Constraints:** Four A100 40GB GPUs; SCARED datasets 1--7 for training and
  held selection; datasets 8/9 remain locked; one seed and a short pilot before
  any scale-up; reuse official pretrained modules whenever possible.
- **Success condition:** Under identical data order, updates, SAV core,
  optimizer, losses, and inference, a mature geometry backbone improves held
  macro EPE by at least 5%, improves Bad2 and metric-depth MAE, and improves EPE
  on at least two of d3k3/d4k3/d5k1. Only then may it receive a longer run.

## Technical Gap

SAV does not use VDA as a final depth predictor. Its `DepthExtractor` obtains
a 32-channel dense temporal feature, applies a learned stride-4 convolution,
and concatenates the result with SAV's 96-channel stereo feature before
building the correlation volume and recurrent context. Consequently, replacing
VDA with a predicted depth map would confound backbone representation with an
output prior. A fair replacement must expose a pretrained dense intermediate
feature with the same spatial role.

VGGT and StreamVGGT have an official pretrained DPT path that maps four
geometry-token layers to a 32-channel feature immediately before their final
depth predictor. CUT3R has an official DPT path from its persistent recurrent
state to a 128-channel feature immediately before its point-map predictor.
These are direct, mature interfaces; no new feature network is needed.

## Method Thesis

- **One-sentence thesis:** A pretrained dense 4D geometry state can replace
  VDA-S's temporal feature inside SAV and improve endoscopic stereo matching
  without changing the stereo optimizer.
- **Why this is the smallest adequate intervention:** Replace one existing
  feature producer and preserve SAV's correlation, context, update, loss, and
  upsampling paths exactly.
- **Why this route is timely:** VGGT, StreamVGGT, and CUT3R encode complementary
  mature forms of multi-frame geometry: bidirectional global attention, causal
  token memory, and recurrent persistent state.

## Contribution Focus

- **Dominant contribution candidate:** Evidence that a particular pretrained
  4D state representation transfers directly into accurate endoscopic stereo.
- **Supporting contribution if the pilot passes:** A common dense-feature
  interface showing whether global, causal-cache, or persistent-state geometry
  is the effective transferable primitive.
- **Explicit non-contributions:** No new attention block, loss, radiometric
  model, post-filter, ensemble, or test-time external predictor.

## Proposed Method

### Complexity Budget

- **Frozen/reused:** Official pretrained geometry model and its official DPT
  head; released SAV checkpoint; existing SAV correlation and recurrent core.
- **New trainable components:** None. The existing SAV stride-4 feature
  convolution and core remain trainable exactly as in the matched baseline.
- **Intentionally excluded:** Learned backbone projector, feature gating,
  multi-backbone fusion, auxiliary distillation, and new supervision.

### System Overview

```text
left or right 5-frame clip
        |
        v
frozen official geometry backbone
        |
        v
official pretrained DPT dense feature before final predictor
        |
        v
existing SAV 32-channel stride-4 convolution
        |
        +---- concatenate with existing SAV stereo/context feature
        |
        v
unchanged AAPC correlation + recurrent update + convex upsampling
```

### Core Mechanism

For VGGT and StreamVGGT, use the input-normalized official aggregator and
official depth DPT head. Capture the 32-channel activation after the pretrained
penultimate depth convolution and before the one-channel depth/confidence
predictor. For CUT3R, run the official recurrent model in sequence order,
capture the 128-channel activation before the final point-map predictor, and
reduce four fixed adjacent channel groups by their mean to obtain 32 channels.
The fixed reduction has no fitted parameters and is preregistered; CUT3R is
rejected as an unfair comparison if this interface is empirically degenerate.

Inputs are resized only to the model's patch multiple and features are resized
back to the SAV crop. Both stereo views are processed independently, matching
the original VDA use. The external model is always frozen and evaluated in
BF16; gradients begin at SAV's existing stride-4 convolution.

### Training Plan

Run four matched seed-0, 200-update pilots with 5-frame SCARED samples,
192x320 crops, six SAV update iterations, LR 3e-5, and the same released SAV
initialization:

1. VDA-S baseline.
2. VGGT dense feature.
3. StreamVGGT dense feature.
4. CUT3R persistent-state dense feature.

No candidate-specific learning rate, loss, update count, or checkpoint
selection is allowed. Evaluate the final step on d3k3/d4k3/d5k1. A candidate
that passes the success condition advances to a matched 500-update confirmation
against VDA-S. Non-finite training, OOM after the documented BF16/sequential
forward implementation, or an invalid feature interface is a feasibility
failure rather than a reason to change the scientific gate.

### Failure Modes and Diagnostics

- **Feature distribution mismatch:** Check finite values, spatial support,
  channel variance, and initial SAV output before training.
- **Geometry model ignores endoscopic motion:** Compare per-frame feature
  temporal change with VDA on training-only clips.
- **CUT3R fixed reduction destroys information:** Measure per-group variance
  and candidate correlation recall before training; do not add a learned
  projector after seeing held results.
- **Large models consume the pilot budget:** Freeze and run left/right
  sequentially in BF16; do not reduce the baseline's data or update count.

## Novelty and Elegance Argument

Backbone replacement alone is not a doctoral contribution. Its role is a
high-value empirical gate. A publishable claim exists only if one mature state
family produces a large controlled gain, after which the method can be reduced
to the transferable state primitive and validated against its matched
global/causal/persistent controls. If all replacements fail, the route is
closed without theoretical embellishment.

## Claim-Driven Validation Sketch

### Claim 1: Mature 4D geometry features materially improve endoscopic stereo

- **Minimal experiment:** Four matched 200-update pilots.
- **Baselines/ablations:** VDA-S, VGGT, StreamVGGT, CUT3R.
- **Metrics:** Held macro EPE, Bad2, MAE, AbsRel, DTCE, plus per-clip EPE.
- **Decisive evidence:** At least 5% EPE gain, Bad2/MAE improvement, and EPE
  gains on at least two of three clips.

### Claim 2: The gain is attributable to a temporal state family

- **Minimal experiment:** Only after Claim 1 passes, compare ordered video
  input against frame-repeat and temporal-shuffle controls for the winning
  backbone.
- **Metric:** Recovery of the winning held EPE gain.
- **Decisive evidence:** Ordered state retains the gain while both controls
  lose at least half of it.

## Experiment Handoff Inputs

- **Must-prove claims:** Large controlled spatial improvement first; temporal
  state specificity second.
- **Must-run ablations:** Matched VDA baseline; global versus causal versus
  persistent state; ordered/repeated/shuffled only for a winner.
- **Critical data/metrics:** SCARED d1--7 training, locked held d3k3/d4k3/d5k1,
  EPE/Bad2/MAE/AbsRel/DTCE.
- **Highest-risk assumptions:** Official intermediate features are spatially
  compatible with rectified stereo and 200 updates are sufficient to adapt the
  unchanged SAV core.

## Compute and Timeline Estimate

- **Pilot compute:** Four GPUs in parallel, one candidate per A100; expected
  4--12 GPU-hours depending on 1B-model throughput.
- **Storage:** Approximately 15GB for official weights plus small pilot
  checkpoints and logs.
- **Scale-up:** Only one passing candidate and its VDA control receive 500
  updates; multi-seed work is explicitly deferred.
