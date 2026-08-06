# Research Proposal: Continuous Spatiotemporal Disparity Reconstruction

## Problem Anchor

- **Bottom-line problem:** Build a stereo video depth model specialized for
  endoscopy that produces a large accuracy gain on all eight SCARED
  dataset8/9 sequences and can support a PhD-level central contribution.
- **Must-solve bottleneck:** Natural-image video priors do not transfer
  reliably to the device, illumination, texture, and large-disparity regime
  of endoscopy; prior selector and output-fusion mechanisms were unstable.
- **Non-goals:** Do not optimize theoretical novelty without a strong metric
  result. Do not rescue the rejected selector/gate/fusion family. Do not add
  modules merely to increase apparent complexity.
- **Constraints:** Use the four local A100 GPUs and seed 0 for pilots. Reuse
  mature pretrained modules wherever possible. Treat dataset8/9 as
  development data when trained on it, and do not describe same-data results
  as held-out performance. FlexEndoStereo is private static stereo, and the
  current NeRF pseudo-GT is not authoritative metric supervision.
- **Success condition:** First, a fixed method must deliver a material
  improvement in EPE, Bad1, and Bad2 across most dataset8/9 clips, with a
  realistic target of at least 10% EPE reduction over promoted SAV. Second,
  the gain must be attributable to one focused mechanism and survive at
  least clip-held-out or device-held-out evaluation before it is called a
  PhD-level contribution.

## Technical Gap

SAV estimates disparity on a coarse grid and uses learned temporal convex
upsampling to recover native resolution. The source-trained low-resolution
expert reduces large EPE tails on difficult endoscopic data but increases
Bad1/Bad2 on FlexEndoStereo. Output-level frequency fusion and spatial gates
cannot recover the lost detail reliably. This points to a bottleneck before
the final output exists: stable coarse correspondence and high-frequency
surface reconstruction are coupled through a fixed-grid upsampler.

Any-Stereo demonstrates that an implicit neighbor mask function can replace
fixed-scale upsampling in iterative stereo and recover spatial detail at
arbitrary resolution. It is image-based. SAV's temporal convex upsampler is
video-aware but remains a discrete fixed-scale decoder. The missing
mechanism is a continuous disparity representation over both spatial
coordinates and time.

## Method Thesis

- **One-sentence thesis:** Represent full-resolution video disparity as a
  continuous query of SAV's coarse spatiotemporal disparity lattice, so
  robust low-resolution matching and endoscopic boundary reconstruction can
  be optimized independently.
- **Smallest adequate intervention:** Preserve the entire pretrained SAV
  matcher, VDA prior, all-pairs correlation, and recurrent update core.
  Replace only its final upsampling operator.
- **Why timely:** It composes the released Any-Stereo continuous spatial
  decoder with SAV's pretrained video representation instead of inventing a
  new matcher or adding a second prediction model.

## Contribution Focus

- **Dominant contribution:** A time-conditioned implicit neighbor mask that
  queries a coarse video disparity field at arbitrary `(t, x, y)`.
- **Supporting contribution:** A time-reversal consistency constraint on the
  same query function; no separate temporal network.
- **Explicit non-contributions:** No selector, branch ensemble, confidence
  gate, new stereo backbone, or monocular-depth output fusion.

## Proposed Method

### Complexity Budget

- Frozen/reused: promoted SAV VDA encoder, convolutional encoder,
  all-pairs correlation, 3D recurrent update block, and Any-Stereo INMF/CFA
  design.
- New trainable component: one continuous reconstruction head.
- Excluded: LAS2 posterior injection unless its standalone/candidate
  diagnostic passes; EndoDAV SSB, which is already falsified.

### System Overview

```text
stereo video -> frozen/reused SAV matcher -> coarse d_t, hidden h_t
left pyramid + query (tau, x, y) + neighboring d/h
    -> continuous spatiotemporal neighbor mask
    -> weighted 3x3x3 coarse disparity reconstruction
    -> native-resolution disparity video
```

### Core Mechanism

For query `q=(tau,x,y)`, let `N(q)` be the 3x3 spatial neighborhood from the
adjacent coarse times `t-1,t,t+1`. The head predicts normalized weights

```text
w_i(q) = softmax_i g_theta(q, h_i, phi_left(q), d_i - d_center)
D_theta(q) = sum_{i in N(q)} w_i(q) d_i .
```

The first pilot restricts `N(q)` to the current time and exactly tests the
mature Any-Stereo spatial mechanism. Temporal neighbors are enabled only if
that pilot improves EPE, Bad1, and Bad2.

For calibrated stereo, `Z=fB/d` and a local disparity error satisfies
`delta Z ~= -(fB/d^2) delta d`. The method operates in disparity rather than
depth so that matching geometry remains linear, while high-resolution image
features determine where the continuous field may cross tissue or occlusion
boundaries.

### Training Plan

1. Initialize the spatial query path from the released Any-Stereo design and
   freeze the SAV core for the kill-shot pilot.
2. Train with the existing supervised sequence disparity loss on
   datasets1-7 or clip-held-out dataset8/9; do not add a loss sweep.
3. If spatial reconstruction passes, add adjacent-time lattice samples and
   one fixed time-reversal consistency term.
4. Only after the head passes LOCO, fine-tune the SAV core jointly and train
   the final all-eight development model.

### Failure Modes and Diagnostics

- If spatial Any-Stereo does not improve all three metrics, the upsampling
  hypothesis is false and the method stops.
- If spatial passes but temporal neighbors do not improve temporal error
  without spatial regression, retain the spatial method and drop the
  temporal claim.
- If gains appear only in same-data training, report an engineering model,
  not a PhD-level method.

### Novelty and Elegance Argument

Any-Stereo represents an image disparity field continuously over `(x,y)`.
SAV learns temporal matching and discrete temporal convex upsampling. The
proposed method is not their serial stacking: it treats SAV's coarse output
as a video lattice and makes time an explicit query dimension of the same
continuous disparity representation. The scientific claim is that
near-field video stereo benefits from separating coarse correspondence from
continuous spatiotemporal reconstruction.

## Claim-Driven Validation Sketch

### Claim 1: Continuous reconstruction fixes the coarse-to-fine bottleneck

- Minimal experiment: replace native SAV upsampling with spatial INMF/CFA,
  freeze the matcher, seed 0, eight clip-LOCO folds.
- Baselines: native SAV upsampler and parameter-matched convolutional
  upsampler.
- Metrics: EPE, Bad1, Bad2 and all-three clip win count.
- Gate: at least 2% macro EPE improvement, Bad1/Bad2 both improve, and at
  least 6/8 clips improve all three.

### Claim 2: Time is a useful coordinate, not extra smoothing

- Minimal experiment: spatial query versus `(t,x,y)` query and time-shuffled
  control.
- Metrics: spatial metrics plus temporal absolute error and time-reversal
  discrepancy.
- Gate: temporal query must improve temporal error and not regress any
  spatial metric.

## Experiment Handoff Inputs

- Must prove: gains arise from continuous reconstruction, not extra
  parameters or output smoothing.
- Must run: native upsampler, spatial INMF, temporal query, shuffled-time
  control.
- Critical datasets: SCARED dataset8/9 development, datasets1-7 LOCO, then
  FlexEndoStereo as a device stress test.
- Highest-risk assumption: the low-resolution expert's EPE/Bad tradeoff is
  caused by reconstruction rather than a biased disparity field.

## Compute and Timeline Estimate

- Spatial pilot: four A100s, eight folds, approximately 4-8 GPU-hours.
- Temporal extension: only after the spatial gate passes, approximately
  8-16 GPU-hours.
- No new annotation is required for the pilot.
