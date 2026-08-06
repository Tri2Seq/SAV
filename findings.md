# Research findings

## 2026-07-28 — StreamVGGT backbone result-to-claim gate

**Verdict:** cached-history mechanism `claim_supported = no`; no-history
backbone transplant `claim_supported = partial` (reviewer confidence: high).

The frozen single-seed development pilot rejects the original mechanism.
Ordered StreamVGGT improves macro EPE by only 3.47% over VDA at step 200 and
improves one of three sequences, below the preregistered 5% and two-sequence
gates. Separately trained no-history is 6.51% better than ordered. Switching
the ordered checkpoint to no-history inference changes EPE from 3.30804 to
3.30713 px, so removing cached preceding-frame K/V does not erase any gain.
The raw epipolar ranking probe also places every StreamVGGT branch below VDA.
No temporal-cache or intrinsic-feature-superiority claim is retained.

The post-selected no-history branch is an engineering confirmation candidate.
It improves development macro EPE by 9.37%, Bad2 by 11.60%, and depth MAE by
10.92% at step 200, with EPE improvement on two of three sequences. Its
step-150 EPE gain is 14.16% with the same two-of-three direction. The paired
development bootstrap remains inconclusive: the 95% EPE-gain interval is
[-2.47%, 19.19%], and it does not represent seed uncertainty.

**Route:** a post-selection addendum was frozen before opening d6/d7. VDA,
ordered, no-history, and singleton must be evaluated together. Confirmation
requires at least 5% macro EPE gain, 6/10 directional keyframes, positive d6
and d7 group directions, improved Bad2 and depth MAE, a paired bootstrap
interval excluding zero, and lower EPE than ordered and singleton. Passing
authorizes two additional seeds for VDA versus no-history; failing terminates
the transplant direction. d6/d7 are branch-locked here but not globally
untouched because of older unrelated project use.

### Protocol correction and final closure

The original ten-video confirmation was unexecutable: d6k5 and d7k5 each
contain one frame and cannot satisfy the 20-frame, `T=5` protocol. All four
branches stopped at d6k5. The d6k1--k4 values exposed before failure were
subsequently reproduced exactly. A hostile review authorized an objectively
forced eight-video correction, while downgrading it to post-selected,
protocol-corrected, branch-locked, partially revealed validation.

On d6k1--k4 and d7k1--k4, no-history improves VDA macro EPE from 2.27127 to
2.17486 px, a 4.245% gain, and improves all 8/8 videos. Bad2, depth MAE, and
AbsRel improve, and no-history beats ordered and singleton. Its 10,000-draw
paired evaluation bootstrap interval is [2.56%, 6.48%]. On the previously
unobserved d7 portion, EPE improves by 3.420% on 4/4 videos with interval
[0.84%, 5.13%]. DTCE worsens from 1.11239 to 1.13541 mm.

Both the combined and d7-specific EPE effects are below the frozen 5%
materiality threshold. `confirmation_pass = false`. Additional StreamVGGT
seeds are cancelled because they would be a post-failure rescue attempt.
The final supported result is a consistent low-single-digit engineering
effect, not a thesis contribution. Cached history remains rejected, and the
StreamVGGT transplant branch is closed.

## 2026-07-27 — Result-to-claim gate: Persistent Task Correction

**Verdict:** `claim_supported = partial` (confidence: medium).

### Evidence currently supported

- For two independent small-learning-rate adaptation runs, adding only the
  per-clip temporal mean of the fine-tuned-minus-released disparity residual
  improves all five reported SCARED datasets 8--9 test metrics over released
  SAV.
- The operation adds a time-constant disparity field, so it preserves SAV's
  frame-to-frame disparity differences up to numerical precision.
- Both seeds improve DRENDS raw DTCE and all official per-sequence
  affine-aligned metrics. Raw DRENDS spatial errors worsen and remain reported.

### Claim that is justified now

For two adaptation runs, projecting each clip's output residual onto its
temporal DC component transfers part of the adaptation's spatial improvement
while exactly retaining SAV's disparity-space temporal differences. It gives
consistent numerical improvements over released SAV on the reported SCARED
test metrics and DRENDS affine-aligned metrics.

### Claims not yet justified

- The AC residual has not yet been shown to be erroneous temporal drift rather
  than useful scene-dependent adaptation.
- A per-clip DC residual may encode clip-specific bias; it is not yet proven to
  be a task-wide endoscopic correction.
- Statistical significance, superiority to simple temporal aggregation, and
  calibration-independent DRENDS spatial gains are not established.
- The method is non-causal in its current full-clip form.

### Required evidence before a strong paper claim

1. Paired cluster-bootstrap or permutation intervals over independent SCARED
   keyframes/datasets and DRENDS sequences, plus additional adaptation seeds.
2. Base/direct/DC-only/AC-only/shuffled-AC/frequency-band attribution.
3. Matched mean, median, low-pass, causal-window/EMA, prediction averaging,
   checkpoint averaging, and weight-interpolation controls.
4. Clip-length, causality, boundary, runtime, and motion-compensated temporal
   consistency studies.
5. An untouched evaluation cohort or an explicit disclosure that datasets
   8--9 informed the final projection, followed by additional external data.

**Route:** supplementary experiments, then repeat the result-to-claim gate.

## 2026-07-27 — First kill-shot results

- SCARED keyframe-cluster bootstrap intervals for PTC EPE exclude zero for both
  initial seeds. DTCE intervals cross zero; no empirical temporal-superiority
  claim is made.
- The reverse DC/AC construction retains the adapted AC but released-model DC.
  It is spatially much weaker than PTC and inherits direct adaptation's DTCE
  degradation. This supports component attribution, although it is not yet a
  complete GT-frequency analysis.
- Scalar, row, and column DC calibration are all weaker than the full
  spatially varying DC on held validation. The effect is not explained by one
  global disparity offset.
- When the affine calibration fitted to released SAV is frozen and reused for
  PTC, both seeds improve MAE, AbsRel, and DTCE on every one of the three
  DRENDS sequences. Method-specific oracle alignment is not the source of the
  reported aligned gain.
- Framewise output interpolation exposes a Pareto trade-off and does not
  consistently dominate PTC across the two seeds. Simple temporal low-pass
  baselines remain in progress and may require revising the hard-DC mechanism.

## 2026-07-27 — Hard-DC kill-shot and mechanism pivot

The validation-locked centered Gaussian-5 residual filter dominates hard-DC
PTC on SCARED test for both initial adaptation seeds. It essentially matches
direct adaptation's EPE (within 0.0003 px) while improving Bad2, depth MAE,
AbsRel, and DTCE relative to direct adaptation. Its DTCE also improves over
released SAV.

**Decision:** the special-hard-DC mechanism is falsified and will not be
protected by further test-set tuning. The active candidate is low-frequency
adaptation residual projection:

`d = d_base + LPF_t(d_adapted - d_base)`.

The current Gaussian filter is a strong baseline, not sufficient algorithmic
novelty. The next mechanism question is whether endoscopic illumination and
motion predict which residual frequencies transfer, enabling a causal,
content-conditioned spectral projection. Five-seed stability and DRENDS
common-gauge transfer must pass before developing that model.

Five-seed SCARED stability now passes: all five aggregate metrics improve for
all five seeds, and the seed-plus-keyframe bootstrap interval excludes zero for
EPE, Bad2, MAE, AbsRel, and DTCE. DTCE improves for 36/40 seed-by-clip pairs.
This supports a strong SCARED result for fixed Gaussian low-frequency residual
projection, while not yet supplying the final algorithmic novelty.

Across 40 seed-by-clip combinations, temporal frequencies 0--3 cycles per
20-frame clip contain 89.8% of adaptation-residual energy and 95.5% of its
GT-referenced spatial error reduction. This supports low-frequency
concentration of the useful adaptation signal. It does not yet prove that a
particular Gaussian cutoff is optimal or causal.

### DRENDS boundary

Gaussian-5 retains a common-gauge spatial gain on DRENDS but slightly worsens
DTCE. Hard-DC remains substantially stronger on the three long illumination
sequences. Therefore the current low-pass cutoff is not domain invariant.
SCARED and DRENDS cannot be combined into one positive frequency-projection
claim until a validation-locked, observable-conditioned cutoff transfers to
both.

Five-seed DRENDS evaluation confirms the boundary. Hard-DC improves all three
common-gauge metrics for 5/5 seeds and improves raw DTCE on average.
Gaussian-5 improves common-gauge spatial metrics for 5/5 seeds but worsens
DTCE for 5/5 seeds. A cutoff/time-scale mismatch is consistent with these
results, but conditioning the cutoff on observables remains a hypothesis.

## 2026-07-27 — Five-seed stability

Three additional 500-step adaptation seeds were trained with the frozen
recipe. Hard-DC PTC improves every aggregate SCARED test metric for all five
seeds. A bootstrap over both adaptation seeds and dataset-stratified keyframe
clips gives intervals excluding zero for EPE, Bad2, depth MAE, and AbsRel.
DTCE has the same aggregate direction for 5/5 seeds but its interval crosses
zero. The robust claim is therefore five-seed spatial improvement plus exact
base-trajectory preservation, not statistically significant DTCE improvement.

## 2026-07-27 — Second result-to-claim gate

**Verdict:** `claim_supported = partial` (confidence: high).

The reviewer judges the five-seed result sufficient as a strong empirical
phenomenon and paper baseline. It does not yet support a mature general
algorithm: hard-DC is beaten on SCARED by a standard Gaussian filter, the same
Gaussian worsens DRENDS DTCE for 5/5 seeds, current operations use double
inference and are non-causal, and datasets 8--9 participated in method
diagnosis.

### Frozen revised claim

Under the frozen small-learning-rate SAV adaptation recipe, transferable error
correction in the output residual is concentrated in spatially varying low
temporal frequencies. Offline hard-DC gives stable spatial gains on SCARED and
the current DRENDS sequences while preserving the base disparity trajectory.
Validation-selected Gaussian-5 nearly retains direct adaptation's spatial gain
and improves SCARED temporal consistency, but its fixed time scale does not
transfer to DRENDS. This is a strong phenomenon and diagnostic baseline, not
yet a general algorithm.

### Required route to an algorithmic claim

1. Build a causal fast/slow EMA bank selected by a tiny gate using only no-GT
   motion, stereo-photometric change, and residual variation.
2. Freeze features, time constants, loss, endpoints, and pass criteria.
   Dataset 8/9 k4 are static pairs and remain outside every video protocol.
3. Evaluate the same frozen model on unused DRENDS Seq03--14/organs. Require
   common-gauge spatial non-inferiority and no systematic DTCE failure.
4. Before untouched evaluation, complete prefix/future, leave-one-out,
   clip-length/frame-rate, motion-compensated consistency, cross-clip
   correction, checkpoint interpolation, and runtime controls.

## 2026-07-27 — Causal global gate: rejected

A six-parameter fast/slow causal EMA gate was trained only on the 24 official
datasets 1--7 clips. Its no-GT features were base disparity motion, image
change, stereo photometric discrepancy and change, and residual innovation.
The oracle gate target RMSE was 0.459. Although it improves hard-DC on held
validation for all five adaptation seeds, fixed causal EMA-0.5 already
dominates it on the initial two seeds. The gate is rejected without test or
untouched evaluation. This falsifies the sufficiency of global clip/time
observables for cutoff selection; it does not falsify spatially local or
motion-aligned reliability.

## 2026-07-27 — Extreme-gap adaptation controls

Five-seed prediction averaging does not beat the best short-adaptation seed on
held validation. Averaging the two strongest checkpoints in weight space gives
a small single-model gain: EPE 3.475 px and depth MAE 2.229 mm, versus
3.523/2.274 for the best constituent. This checkpoint soup was used only as a
stable initialization for a predeclared four-seed continuation.

Continuing that initialization for 2,000 steps at `1e-5` produces a large and
reproducible in-distribution gain. All four seeds reach EPE below 2.84 px on
held d3k3/d4k3/d5k1. Their aggregate checkpoint trajectory is:

| continuation | EPE | bad-2px | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|
| 500 steps | 3.080 | 41.38% | 2.016 | 0.03496 | 0.8029 |
| 1,000 steps | 2.929 | 39.89% | 1.917 | 0.03297 | 0.7994 |
| 2,000 steps | **2.800** | **37.44%** | **1.846** | **0.03178** | **0.7950** |

The four-seed 2,000-step weight soup is a single model with
2.764 px EPE, 1.826 mm MAE, and 0.7944 mm DTCE. However, on the previously
used d8/d9 k0--3 diagnostic set, its Gaussian-5 output scores 1.556 px EPE.
This remains positive over released SAV but is weaker than short-adaptation
LFRP. Long continuation is therefore retained as a strong supervised
upper baseline, not as the cross-distribution solution.

An all-checkpoint trajectory SWA improves the long model's diagnostic EPE only
to 1.550 px. In contrast, the parameter mean of all five short-adaptation
seeds, followed by Gaussian-5 LFRP, reaches 1.538 px EPE, 19.56% bad-2,
1.475 mm MAE, 0.02237 AbsRel, and 0.7717 mm DTCE. It nearly matches the
five-model output ensemble (1.534 px) while using one adapted checkpoint.
Relative to released SAV, all five metrics improve.

On the three already used DRENDS Colon illumination sequences, the same
five-seed weight soup with hard-DC PTC reaches 10.577 mm common-gauge MAE,
0.07181 AbsRel, and 7.462 mm DTCE, versus 10.918/0.07509/7.559 for released
SAV. This supports cross-seed task-vector consensus plus a sequence-scale
temporal projection. It does not remove the current double-inference,
non-causal, or untouched-dataset limitations.

## 2026-07-27 — Local static-expert headroom

DEFOM is worse than the adapted SAV model as a whole on held validation, but
is locally more accurate on 24.1% and 27.2% of valid d4/d5 pixels. A
clip-constant per-pixel oracle field would reduce EPE from 4.67/4.80 px to
3.97/3.79 px for the initial soup, and still offers 3.10/3.11 px versus
3.52/4.12 for the stronger 1,000-step model. The local-expert direction
therefore retains 12--24% headroom after long adaptation.

A small gate trained on d1--7 using disparity disagreement and stereo
photometric features does not realize this headroom. Its best four-seed result
is 3.510 px EPE, weaker than the 3.475 px primary soup. The learned gate is
rejected; the oracle result motivates motion-aligned local reliability rather
than a larger version of the same photometric gate.

## 2026-07-27 — Middlebury curriculum result-to-claim gate

**Verdict:** `claim_supported = partial` (confidence: high), restricted to
early sample efficiency.

Middlebury-to-SCARED ordered adaptation improves all held-development metrics
at 100 and 200 target updates. At step 200, EPE improves from 4.6724 to 4.1530
and depth MAE from 3.1474 to 2.6996. At step 500 it is worse than direct
adaptation on every metric (EPE 4.5347 versus 4.1843).

Middlebury-only spatial adaptation is negative overall. Restricting the target
stage to spatial or temporal modules, adding surface-radiance augmentation, or
projecting parameters to retain the Middlebury task direction does not rescue
the long-horizon result. The strongest supported statement is therefore:
Middlebury initialization accelerates early SCARED fine-tuning in a
single-seed development experiment, but does not improve converged accuracy.
Disparity-specific transfer and source-task retention remain unproven.

d8k4/d9k4 are static pairs and are excluded from video evaluation.

## 2026-07-27 — Four-mechanism single-seed gate

Four matched 500-step mechanisms were compared: supervised temporal disparity
increments, disparity-range risk, GT-correspondence photometric-hard risk, and
surface-gradient risk. Only disparity-range weighting retained improvements in
all four spatial metrics at step 500 without a material DTCE change: EPE
4.1843 to 4.1722, bad-2 47.9989% to 47.5530%, depth MAE 2.6983 to 2.6807 mm,
and AbsRel 0.04889 to 0.04862. The 0.29% EPE gain is too small for an
algorithmic claim.

The gain is localized to difficult d5k1 (6.0686 to 5.9528 EPE), while temporal
increment supervision instead improves d3k3 and d4k3 but harms d5k1. Range
weighting improves every d5 disparity quartile, so the result is not a
large-bin metric artifact. This complementarity selects coupled range-motion
risk as the next single-seed mechanism gate.

## 2026-07-27 — Range-motion coupling gate

Coupling disparity-range weights to supervised temporal increments improves all
five held-development metrics over direct adaptation and over range-only
training at step 500. It reaches 4.1682 EPE, 47.4509% bad-2, 2.6756 mm depth
MAE, 0.04856 AbsRel, and 0.81459 mm DTCE. The direct reference is
4.1843/47.9989/2.6983/0.04889/0.81508.

Simple addition, motion trimming, and log-disparity increments are weaker.
The selected coupling still worsens d4k3 and improves aggregate EPE by only
0.39%, so it is retained as a positive mechanism seed rather than a claim.

## 2026-07-27 — Surface-shape interaction

Adding a surface-gradient term to the selected range-weighted temporal
increment mechanism reaches 4.1332 EPE, 47.1629% bad-2, 2.6428 mm depth MAE,
0.04793 AbsRel, and 0.81441 mm DTCE. This improves all five aggregate metrics
over direct adaptation and increases the EPE gain to 1.22%.

The effect is not yet clip-uniform: d3k3 and d5k1 improve, while d4k3 worsens.
An inverse photometric-risk refinement has the complementary pattern, improving
d3k3/d4k3 while harming d5k1. A combined reliability-calibrated
range-motion-surface objective is therefore the next single-seed gate.

## 2026-07-27 — Reliability calibration and dataset 8/9 boundary

Combining inverse photometric risk with the range-motion-surface objective is
negative on held development; all four calibrations lose the 4.1332 EPE
surface interaction. The photometric term is rejected.

The frozen range-motion-surface candidate improves all five metrics over
matched direct seed-0 adaptation on the already-used d8k0--3/d9k0--3 video
diagnostic: EPE 1.54059 to 1.53806, bad-2 19.5962% to 19.5652%, depth MAE
1.47761 to 1.47567 mm, AbsRel 0.022412 to 0.022371, and DTCE 0.77927 to
0.77864 mm. Dataset 8 and dataset 9 each improve separately, and 6/8
keyframes improve EPE. The 0.16% EPE margin is not a large gap.

d8k4 and d9k4 each contain only one frame, so SAV's video sliding-window
inference returns no predictions. Re-extracting both from the raw release with
`scared_toolkit` (subpixel scale 128) produces byte-identical rectified images,
disparities, and calibration files. Their one-frame status is intrinsic, not a
processing failure. They are excluded from video evaluation and will not be
manufactured into video evidence by frame repetition.

## 2026-07-28 — Surface strength gate

Surface-gradient weights 0.0625, 0.125, 0.5, and 1.0 do not improve upon the
selected 0.25 setting. Their held-development EPE values are respectively
4.1428, 4.1616, 4.1502, and 4.2488, versus 4.1332 at 0.25. The non-monotonic
response rejects further scalar tuning. The next gate changes surface
coordinates and differential order rather than optimization hyperparameters.

## 2026-07-28 — Geometry coordinates and trajectory averaging

Multi-scale disparity, multi-scale log-disparity, multi-scale inverse-disparity,
and slope-plus-curvature objectives reach 4.1820, 4.1470, 4.1444, and 4.1421
held EPE. None beats the selected single-scale disparity slope at 4.1332.

The selected mechanism has complementary step-400 and step-500 checkpoints.
Their weight average reaches 4.0953 EPE and improves all five held metrics over
direct adaptation. On dataset 8/9 k0--3 it reaches 1.53878 EPE, weaker than the
single step-500 mechanism at 1.53806. Trajectory averaging is therefore an
engineering control, not the cross-dataset solution.

## 2026-07-28 — Recurrent range-risk placement

Applying disparity-range risk to all six recurrent refinements, while retaining
temporal and surface risks only at the final output, reaches 4.0493 held EPE
versus 4.1843 for matched direct adaptation. It improves all five metrics and
all three held clips. Temporal-at-all (4.2108), surface-at-all (4.1676), and
all-risks-at-all (4.0615) form nontrivial placement controls: the gain is not
generic deep supervision.

The result does not transfer to aggregate dataset 8/9 EPE. Range-at-all reaches
1.54121 versus 1.54059 direct: dataset 8 improves, dataset 9 worsens. Its other
four aggregate metrics improve slightly. The stronger supported mechanism is
therefore currently in-distribution recurrent range shaping; it cannot be
claimed as a general endoscopic video solution.

The final-only range-motion-surface candidate remains the transferable
fallback, improving both dataset-level EPE aggregates and all five total
metrics, but by only 0.16% total EPE.

## 2026-07-28 — Recurrent-risk result-to-claim gate

**Verdict:** `claim_supported = partial` (confidence: high).

The independent reviewer supports two narrow statements. First, risk placement
within recurrent refinement matters: range-at-all improves held EPE by 3.23%
and all five metrics/3 clips, while temporal-at-all and surface-at-all are
negative controls. Second, the conservative final-only objective has small but
directionally consistent dataset 8/9 evidence: all five aggregate metrics,
both dataset-level EPE aggregates, and 6/8 clip EPE values improve.

The evidence does not support significant or robust endoscopic-video
superiority, generality, SOTA, or a completed doctoral contribution. The
final-only test EPE change is only 1.540592 to 1.538061 (0.16%), range-at-all
fails aggregate test EPE and dataset 9, only three clips drove held selection,
and dataset 8/9 has been inspected repeatedly. Loss reweighting, winner's
curse, and seed variation remain live alternative explanations.

The frozen next route is: matched multi-seed comparison for final-only and
direct; clip-level paired intervals; DREND independent confirmation;
leave-one-dataset-out validation; full component and generic hard-pixel/deep
supervision controls; and preregistered disparity/motion/surface-gradient
stratification. This gate does not authorize stronger claims before those
tests pass.

An isolated `scared_toolkit` re-extraction confirms this is source-data design,
not preprocessing corruption. The raw k4 directories have no video or sequence
GT archives, the toolkit explicitly handles the fifth keyframe as one frame,
and all regenerated rectified images, disparities, and calibration files are
byte-identical to `scared_processed`. No dataset files were replaced.

## 2026-07-28 — Five-seed range-motion-surface rejection

The frozen final-only range-motion-surface objective was compared with matched
direct adaptation over seeds 0--4. Both methods use 500 updates, the same
initial SAV checkpoint, optimizer, EndoDAV datasets 1--7 training split, and
per-seed data order. Dataset 8/9 evaluation contains only k0--3; the static
d8k4/d9k4 samples remain excluded.

On held d3k3/d4k3/d5k1, mean EPE changes from 4.03205 to 4.02281 px
(-0.229%). Only 3/5 seeds and 8/15 seed-video pairs improve. A hierarchical
bootstrap over matched seeds and videos gives a 95% interval
[-0.05477, 0.03630] px.

On the eight dataset 8/9 videos, mean EPE changes from 1.536587 to 1.535541 px
(-0.068%). Four of five seed aggregates improve, but only 19/40 seed-video
pairs improve and the 95% interval is [-0.003679, 0.000818] px. Bad-2, depth
MAE, AbsRel, and DTCE also have intervals crossing zero. Three of four dataset
8 videos worsen in mean EPE, while all four dataset 9 videos improve; the
effect is therefore distribution- and clip-dependent.

**Independent result-to-claim verdict:** `claim_supported = no` (confidence:
high). The five-seed experiment rules out stable or practically meaningful
improvement. The objective is rejected as a main method; it will not receive
more scalar tuning, longer training, or additional seeds. The only supported
statement is a near-neutral regularization trend. The next route returns to
the stronger five-seed LFRP signal and first tests whether residual-only
low-pass filtering beats generic prediction smoothing, ensembling, and causal
delay-matched controls before attempting a single-pass causal distillation.

## 2026-07-28 — LFRP specificity gate: rejected

Five-seed controls show that filtering the adaptation residual is not the
special mechanism. On SCARED, residual Gaussian-5 slightly worsens EPE
(+0.00027 px), while applying the same low-pass directly to the adapted
disparity gives comparable spatial accuracy and much better DTCE. On DRENDS,
generic smoothing reduces DTCE but worsens spatial MAE by about 0.49 mm. The
supported observation is a spatial/temporal Pareto gap, not residual-frequency
specificity.

## 2026-07-28 — Frozen motion-aligned transport

A frozen offline filter transports adapted disparities along RAFT-small
left-image flow, weights a centered five-frame window by temporal Gaussian
weights and forward/backward flow-cycle confidence, and averages only valid
transported hypotheses. Radius 2, sigma 1, mean reduction, and flow confidence
were selected on held d3k3/d4k3/d5k1 before broader evaluation.

On SCARED dataset 8/9 k0--3, seed-0 EPE changes from 1.54059 to 1.53923 px
and DTCE from 0.77927 to 0.76930 mm; all five aggregate endpoints improve.
Across five matched adaptation seeds, all five seed aggregates improve every
endpoint. DTCE improves for all 40 seed-video pairs with a hierarchical 95%
interval of [-0.01461, -0.00468] mm. The EPE interval
[-0.00352, 0.00045] px still crosses zero.

The same frozen operation improves DRENDS Seq00--02 common-gauge DTCE for all
15 seed-sequence pairs. It also improves common-gauge MAE, AbsRel, and DTCE on
all three DEFOM-Stereo sequences, showing that the behavior is not unique to
SAV fine-tuning.

On untouched DRENDS Seq03--14, spanning four organs and three illumination
levels, motion transport applied to direct seed-0 adaptation improves
common-gauge MAE/AbsRel on 9/12 sequences and DTCE on 10/12. All three paired
bootstrap intervals exclude zero. More decisively, applying the same frozen
transport directly to released SAV, with no SCARED adaptation, improves
MAE 9.68890 to 9.68481 mm, AbsRel 0.070489 to 0.070452, and DTCE 6.30183 to
6.27186 mm; each improves on 9/12 sequences and has a strictly negative 95%
interval.

Generic image-coordinate Gaussian smoothing attains lower DTCE but materially
harms DRENDS spatial accuracy, whereas motion transport gives a smaller
temporal gain without that spatial penalty. The current evidence supports a
small cross-model, cross-dataset offline stabilizer and a Pareto improvement,
not SOTA stereo accuracy, real-time use, or a completed doctoral contribution.
The main alternative explanation is still generic motion-compensated
low-pass filtering. The required mechanism kill-shot is raw/identity-flow/
correct-flow/wrong-flow comparison on both released and adapted SAV, followed
by motion/occlusion/illumination strata and a single-pass model that internalizes
the transport objective.

## 2026-07-28 — Material-point transport training

The offline result motivated a single-pass training objective. Frozen
RAFT-small estimates current-to-previous left-image flow during training only.
The previous predicted and target disparities are warped to the current image;
the auxiliary loss penalizes the difference between the predicted and target
material-point disparity increments. Deployment remains one native SAV forward
pass with no RAFT, future frames, or additional parameters.

Four matched 500-step seed-0 runs used auxiliary weights 0.1, 0.25, 0.5, and
1.0. The response is non-monotonic: held EPE deltas versus direct adaptation
are +0.02285, -0.02175, +0.02434, and -0.04034 px. Weight 1.0 was frozen
because it improves all five endpoints on all three held clips. It reaches
4.14393 EPE, 47.2671% bad-2, 2.65393 mm MAE, 0.048202 AbsRel, and
0.812657 mm DTCE, versus 4.18427/47.9989/2.69833/0.048894/0.815079 direct.

On the frozen dataset 8/9 k0--3 video protocol, the single-pass model improves
all five aggregates: EPE 1.540592 to 1.537676 px, bad-2 19.5962% to
19.5359%, MAE 1.477609 to 1.475812 mm, AbsRel 0.0224124 to 0.0223773,
and DTCE 0.779271 to 0.777693 mm. DTCE improves on 8/8 clips with a 95%
interval [-0.00252, -0.00084] mm. Spatial intervals cross zero. Static k4 is
excluded by construction.

On untouched DRENDS Seq03--14, the single-pass model improves matched direct
adaptation from 9.81285 to 9.79971 mm MAE, 0.070758 to 0.070652 AbsRel, and
6.32088 to 6.31779 mm DTCE. Each endpoint improves on 8/12 sequences, but
the intervals cross zero. It does not beat released SAV on DRENDS aggregate,
so the supported claim is improved SCARED adaptation, not universal external
superiority.

## 2026-07-28 — Correct-correspondence mechanism kill-shot

The frozen offline filter was evaluated on untouched DRENDS with raw,
identity-flow, correct RAFT-flow, and temporally shuffled RAFT-flow controls,
for both released and adapted SAV inputs. All variants share the same
five-frame Gaussian weights, reducer, and released-SAV affine gauge.

For adapted SAV, correct flow improves over raw with strictly negative
bootstrap intervals for MAE, AbsRel, and DTCE. Relative to shuffled flow,
correct flow changes MAE by -0.1084 mm (12/12 sequences), AbsRel by
-0.000763 (12/12), and DTCE by -0.09228 mm (8/12); all three intervals are
strictly negative. Released SAV gives the same spatial conclusion, while its
correct-versus-shuffled DTCE interval crosses zero.

Identity flow reduces DTCE much more aggressively but worsens MAE by about
0.51 mm. Correct flow beats identity flow in spatial MAE on 12/12 released
sequences and 11/12 adapted sequences. Thus unaligned smoothing buys temporal
stability by blurring different material points, whereas correct transport
occupies a spatial/temporal Pareto point. This rejects the strongest
"any low-pass works" alternative, while not by itself establishing that RAFT
warping is algorithmically novel.

The optional offline system applies the same frozen transport to the
single-pass model. On SCARED dataset 8/9 k0--3 it reaches 1.536510 EPE,
19.4945% bad-2, 1.473505 mm MAE, 0.0223521 AbsRel, and 0.768628 mm DTCE.
Against direct adaptation, all five aggregates improve; EPE improves on 6/8,
DTCE on 8/8, and the MAE and DTCE intervals exclude zero. This is an offline
accuracy/stability operating point, not the primary deployment claim.

## 2026-07-28 — Five-seed material-point transport

The frozen training weight 1.0 was compared with matched direct adaptation over
seeds 0--4. All runs use the same released checkpoint, 500 updates, optimizer,
data order per seed, and EndoDAV datasets 1--7 training split.

On held d3k3/d4k3/d5k1, MPT improves mean EPE from 4.03205 to 3.99473 px,
bad-2 from 46.2214% to 45.8701%, MAE from 2.64331 to 2.61687 mm, AbsRel
from 0.047482 to 0.047014, and DTCE from 0.812094 to 0.810068 mm. All five
hierarchical intervals exclude zero. Spatial endpoints improve for 4/5 seed
means; DTCE improves for 5/5 seeds and 14/15 seed-clip pairs.

On dataset 8/9 k0--3, EPE changes from 1.536587 to 1.534353 px with 4/5
seed means and 23/40 seed-clip pairs improving. Its interval
[-0.005506, 0.000054] narrowly crosses zero. MAE and AbsRel show the same
borderline behavior. Bad-2 improves for 5/5 seed means but its clustered
interval crosses zero. DTCE is durable: 5/5 seeds and 39/40 seed-clip pairs
improve, with interval [-0.002001, -0.000592] mm.

The independent strict audit remains `claim_supported = partial` with high
confidence. Multi-seed held evidence now rules out a seed-0 accident, but the
test spatial interval still prevents a broad "stable depth-accuracy
improvement" claim. Dataset 8/9 is a repeatedly inspected final benchmark, not
an untouched confirmation. The next decisive experiment is the frozen
training-time falsifier: correct versus identity and shuffled flow, and
ground-truth versus zero material-point increments.

## 2026-07-28 — Training-target falsifier and survivor

Five matched seed-0 training controls crossed correct, identity, and temporally
shuffled flow with ground-truth or zero disparity increments. On held
d3k3/d4k3/d5k1, correct-flow GT supervision beats identity-flow GT and
shuffled-flow GT on every aggregate endpoint. This preserves the claim that
the material-point correspondence is useful.

The target mechanism does not survive unchanged. Correct-flow zero-increment
supervision improves held EPE from 4.18427 to 4.10984 px, MAE from 2.69833 to
2.64856 mm, AbsRel from 0.048894 to 0.048034, and DTCE from 0.815079 to
0.811828 mm. It also outperforms correct-flow GT supervision on every held
aggregate. Therefore the ground-truth increment itself is not the source of
the SCARED gain; correct-flow zero-increment is the stronger frozen survivor
and a required baseline.

On SCARED dataset 8/9 k0--3, correct-flow zero-increment improves direct
adaptation from 1.540592 to 1.535628 px EPE, 19.5962% to 19.4583% bad-2,
1.477609 to 1.471037 mm MAE, 0.0224124 to 0.0223242 AbsRel, and 0.779271 to
0.777617 mm DTCE. It improves the four spatial endpoints on 6/8 clips and
DTCE on 7/8. Dataset-clustered paired bootstrap intervals are strictly
negative for all five endpoints. Static k4 is excluded.

The external result prevents a universal zero-change story. On untouched
DRENDS Seq03--14, zero-increment changes matched direct MAE by -0.01161 mm
but DTCE by +0.01164 mm; both intervals cross zero. Relative to GT-increment,
zero-increment worsens DTCE by +0.01473 mm on 10/12 sequences, with a
strictly positive interval [0.00138, 0.02937] mm. A fixed GT target and a
fixed zero target are therefore both incomplete.

The supported claim remains narrow: correct material-point alignment is
useful, while the material-point disparity change is an uncertain quantity.
The next preregistered mechanism estimates that reliability from agreement
between forward and backward ground-truth increments and RAFT cycle
confidence, shrinks unreliable increments toward zero, and compares against
a pixel-permuted reliability map. Correct-flow zero-increment first requires
five-seed confirmation and is not yet the main method.

## 2026-07-28 — Five-seed zero-increment rejection

The frozen correct-flow zero-increment survivor was evaluated over the same
five matched seeds. It fails its preregistered stability gate. On dataset 8/9
k0--3, EPE improves for 4/5 seed means but its hierarchical interval is
[-0.00562, 0.00432] px. MAE improves for 4/5 seeds with interval
[-0.00772, 0.00029] mm. DTCE improves for only 3/5 seeds with interval
[-0.00152, 0.00092] mm. Static k4 remains excluded.

Held EPE has a negative interval and held DTCE improves for all 5 seeds and
15/15 seed-clip pairs, but held MAE, AbsRel, and bad-2 do not pass. The
single-seed all-endpoint result is therefore a winner's-curse result rather
than a stable main method. Zero-increment remains a necessary endpoint
control. The more stable positive training result is still GT-increment DTCE
on the final video protocol (5/5 seeds, 39/40 seed-clips, negative interval).

The reliability-shrinkage experiment remains justified because fixed GT and
fixed zero targets fail in complementary ways. Its gate is not improvement
over direct adaptation alone: it must beat matched centered-GT,
centered-zero, and pixel-shuffled reliability controls.

## 2026-07-28 — Increment-reliability shrinkage: rejected

A preregistered three-frame shrinkage target used forward/backward
ground-truth increment agreement and RAFT cycle confidence. Four matched
seed-0 500-step runs compared centered zero, centered GT, the proposed local
reliability, and a pixel-permuted reliability map. Selection used only held
d3k3/d4k3/d5k1.

The proposed reliability target fails its causal gate. Its held EPE/MAE/DTCE
are 4.28199 px, 2.79464 mm, and 0.814698 mm. Centered zero reaches
4.08729/2.61267/0.810964, while shuffled reliability reaches
4.17318/2.71118/0.812277. Relative to shuffled reliability, the proposed map
worsens EPE by 0.10881 px, MAE by 0.08346 mm, and DTCE by 0.00242 mm.
Relative to centered zero, it is worse on every aggregate endpoint.

This rejects local forward/backward increment agreement as the required
uncertainty mechanism. No temperature, threshold, or alternative reliability
formula will be tuned on the final videos. Dataset 8/9 and DRENDS were not
evaluated for this rejected candidate.

## 2026-07-28 — Preregistered privileged transport distillation

The next candidate distills only the offline operator that already passed
cross-dataset and cross-backbone controls. A frozen 500-step direct-adaptation
teacher predicts a five-frame training clip. Correct RAFT flow transports the
four neighboring predictions to the center. Fixed sigma-1 Gaussian time
weights and forward/backward flow-cycle confidence produce the same weighted
mean as the validated offline method.

The student starts from the identical direct checkpoint. The transported
teacher mean replaces, rather than augments, the supervised target; there is
no GT loss, distillation coefficient, gate, new head, or deployment module.
Inference remains one native SAV forward pass.

Four matched seed-0, 500-step branches use correct flow, identity flow,
video-shuffled flow, and the raw frozen center prediction. Selection is
restricted to held d3k3/d4k3/d5k1. Correct-flow distillation must improve
EPE, MAE, and DTCE on at least 2/3 clips, recover at least half of the
offline teacher gain, beat shuffled flow on all three endpoints, and preserve
identity smoothing's temporal gain while improving its spatial endpoints.
Failure on any gate rejects the route without testing dataset 8/9.

## 2026-07-28 — Privileged transport distillation: rejected

All four preregistered seed-0 branches completed 500 steps and were selected
only on held d3k3/d4k3/d5k1. Correct-flow distillation strongly improves the
direct-adaptation baseline: mean EPE changes from 4.18427 to 3.77612 px, MAE
from 2.69833 to 2.45962 mm, and DTCE from 0.815079 to 0.809122 mm. The three
primary endpoints improve on 2/3, 3/3, and 3/3 clips, respectively.

The improvement does not pass the causal controls. Video-shuffled transport
reaches 3.70226 px EPE, 2.43150 mm MAE, and 0.800164 mm DTCE. Correct
transport is therefore worse by 0.07386 px, 0.02812 mm, and 0.00896 mm,
losing on every clip for all three primary endpoints. Correct transport also
recovers only 45.9% of the offline teacher's DTCE gain, below the
preregistered 50% threshold. Identity-flow distillation is weaker spatially,
and correct transport retains 81.1% of its temporal gain, so the identity
gate alone passes.

The large common improvement is attributable to a second stage of recurrent
self-distillation or regularization, not specifically to correct
material-point transport. This candidate is rejected without any dataset
8/9 evaluation. The final video protocol remains dataset 8/9 keyframes 0--3
only; static keyframe 4 is excluded.

## 2026-07-28 — Preregistered frozen-base transport-residual gate

The raw-teacher PMTD student is frozen as the common self-distilled base.
For each center frame, the original frozen teacher supplies a transport
residual: the exact five-frame transported mean minus its raw center
prediction. Adding this residual to the frozen common base is an oracle for
whether correct material transport remains compatible after removing the
large shared self-distillation effect.

Before any adapter training, held d3k3/d4k3/d5k1 compare raw base plus
correct, identity, and temporally shuffled transport residuals. The exact
validated operator is fixed: radius 2, sigma-1 Gaussian mean, RAFT-small
forward/backward cycle confidence. Correct residual must improve raw EPE,
MAE, and DTCE; improve EPE and MAE on at least 2/3 clips; and beat both
identity and shuffled residuals in aggregate EPE and MAE. Failure rejects
the route before adapter implementation or dataset 8/9 access.

If the oracle passes, SAV and the common base remain frozen and four matched
seed-0 branches train only one identical two-layer residual adapter:
correct, identity, shuffled, and zero residual. Correct must beat the frozen
base on EPE/MAE/DTCE, beat shuffled on all three, beat identity spatially
without temporal Pareto domination, recover at least 50% of each oracle
gain, and improve each primary endpoint on at least 2/3 clips. No scalar,
window, adapter-width, learning-rate, or reducer search is permitted.

## 2026-07-28 — Frozen-base transport-residual oracle: rejected

The held-only oracle shows that correct transport residuals remain compatible
with the stronger self-distilled base. Relative to the frozen raw base,
correct residuals improve mean EPE from 3.78095 to 3.77815 px, MAE from
2.46407 to 2.46108 mm, and DTCE from 0.810018 to 0.799688 mm. All three
endpoints improve on 3/3 clips.

The causal spatial gate nevertheless fails. Identity residuals reach 3.77697
px EPE, beating correct residuals by 0.00118 px. Temporally shuffled residuals
reach 3.77812 px, beating correct residuals by 0.00003 px. Correct residuals
do have the best MAE of the three transported variants, but the preregistered
gate requires both EPE and MAE against both controls.

The margins are small, but the gate cannot be relaxed after observation.
No residual adapter is trained, and dataset 8/9 remains untouched. This
closes explicit transport distillation: correct material transport has a
repeatable inference-time temporal benefit, but the current evidence does
not support its causal internalization into a native SAV deployment.

## 2026-07-28 — Preregistered material-transport system gate

The distillation route is closed, but two independently supported mechanisms
remain: ground-truth material-point increment training and exact inference-time
material-point aggregation. Their fixed composition is evaluated without new
training or parameters. The seed-0, weight-1, 500-step increment model supplies
the disparity video; the exact radius-2, sigma-1, flow-cycle-confidence
Gaussian mean supplies the inference operator.

Held d3k3/d4k3/d5k1 compare correct, identity, and temporally shuffled flow.
The composition advances only if correct flow improves the unfiltered
increment model in EPE, MAE, and DTCE on at least 2/3 clips; beats shuffled
flow in aggregate EPE, MAE, and DTCE; improves EPE and MAE over identity flow
while retaining at least 80% of any identity DTCE gain; and beats the existing
direct-adaptation plus correct-flow system in all three primary endpoints.
The operator, window, reducer, confidence, training checkpoint, and seed are
fixed. Failure closes the composition without dataset 8/9 access.

## 2026-07-28 — Material-transport system gate: rejected

Correct inference-time aggregation improves the increment-trained model on
all three held clips. Mean EPE changes from 4.14393 to 4.13970 px, MAE from
2.65393 to 2.64958 mm, and DTCE from 0.812657 to 0.800165 mm. The composition
also beats direct adaptation plus correct aggregation on all five endpoints
and all three clips.

The flow-control gate repeats the frozen-residual result. Correct aggregation
has 0.00026 px worse EPE than temporally shuffled aggregation and 0.00124 px
worse EPE than identity aggregation. It improves MAE over both controls and
DTCE over shuffled, but identity has lower DTCE. Thus correct material flow
does not uniquely explain the aggregation benefit after strong adaptation.

The composition is rejected without dataset 8/9 access. Output transport,
transport-target distillation, frozen residual distillation, and the composed
training/inference system are now closed. The supported result is narrower:
material-point increment supervision transfers a small stable temporal gain,
and aggregation improves temporal consistency, but generic local smoothing
remains an equally strong explanation for the latter on adapted SCARED.

## 2026-07-28 — Material-point counterfactual radiance commutation

The next route intervenes on observation radiance rather than disparity.
At a GT stereo correspondence, the per-channel right-minus-left log-radiance
residual is measured. RAFT transports the same material point from a target
frame to one adjacent frame, where its observed stereo-radiance residual is
sampled. A GT-disparity z-buffer then replaces only the target right-view
radiance so the current geometry is unchanged but the material point receives
its real cross-view radiance relationship from the adjacent time.

The full 24-clip training-split renderer audit passes before model training.
Cycle-valid support covers 89.81% of GT-valid pixels, newly saturated support
is 0.80%, and correct/shuffled residual histograms have zero total variation.
Natural absolute log-radiance residual median/p90 are 0.0466/0.2750; the
counterfactual values are 0.0444/0.2624, inside the observed range.

Four matched seed-0, 500-step branches are preregistered with identical
initialization, data order, and two-forward compute: paired clean; correct
counterfactual augmentation without commutation; correct counterfactual with
commutation; and material-shuffled commutation. The complete method must
improve held EPE by at least 2% over paired clean; improve EPE, bad-2, MAE,
and AbsRel without worsening DTCE; beat augmentation-only in EPE and MAE;
beat shuffled commutation in EPE, MAE, and DTCE; and improve EPE/MAE on at
least 2/3 held clips. It must also preferentially improve the natural
photometric-discrepancy top quartile and reduce clean/counterfactual prediction
disagreement relative to both augmentation-only and shuffled commutation.
Failure closes the route without dataset 8/9 access or scalar/window tuning.

## 2026-07-28 — Material-point radiance commutation: rejected

All four matched seed-0 branches completed exactly 500 finite updates. On the
held d3k3/d4k3/d5k1 selection clips, correct commutation improved paired-clean
EPE from 4.15376 to 4.00978 px (3.47% relative), bad-2 from 47.4243% to
46.9736%, MAE from 2.66477 to 2.57609 mm, AbsRel from 0.048356 to 0.046666,
and DTCE from 0.814775 to 0.811817 mm. It also beat augmentation-only and
shuffled commutation on aggregate held EPE, MAE, and DTCE. The high natural
photometric-discrepancy quartile improved more than the low quartile, and the
correct model had lower clean/counterfactual prediction disagreement than the
augmentation-only and shuffled models. The preregistered held gate passed.

The frozen dataset 8/9 k0--3 test rejects the material-identity claim. Correct
commutation changes paired-clean EPE from 1.540588 to 1.538527 px, only 0.134%
relative, and MAE from 1.478227 to 1.472685 mm. It improves EPE on 5/8 clips,
MAE on 6/8, and DTCE on 8/8, so a weak regularization trend is plausible.
However, shuffled commutation is better than correct commutation on every
aggregate endpoint: 1.531394 versus 1.538527 px EPE, 19.4056% versus 19.5153%
bad-2, 1.471313 versus 1.472685 mm MAE, 0.022305 versus 0.022357 AbsRel, and
0.775184 versus 0.776430 mm DTCE. Correct wins EPE/MAE on only 3/8 clips and
DTCE on 0/8. Static d8k4/d9k4 remains excluded and was not accessed.

An independent result-to-claim audit returns `claim_supported = no` with high
confidence. The held result supports at most a selected counterfactual
consistency regularizer; it does not support causal material-point invariance
or material-identity specificity. Multi-seed expansion is cancelled because
it cannot repair a failed shuffled-identity control. Future methods must not
reuse radiance commutation, output transport, transport distillation, fixed
material-point increment targets, or local increment-reliability shrinkage as
their central mechanism. A new candidate must change the stereo evidence
model itself and must isolate its endoscopic structure before final-test
access.

## 2026-07-28 — Epipolar-jet correlation evidence gate: rejected

The first post-radiance candidate changes the stereo evidence model directly.
Instead of correlating only corresponding feature rows, it integrates frozen
SAV feature agreement along a small bank of locally integrable disparity
jets. The intended endoscopic premise is that smooth tissue produces coherent
first- and second-order disparity variation inside a local support, whereas
frontoparallel correlation ignores that structure. Fixed jets are compared
against the original diagonal path and an equal-size bank of shuffled paths
before any module is trained.

The preregistered held-only probe used all 20 frames from d3k3, d4k3, and
d5k1, offsets {-4, -2, -1, 0, 1, 2, 4}, and the released frozen SAV features.
The original diagonal path achieved macro top-1 accuracy 0.29131. Fixed
integrable jets fell to 0.26582, with per-clip changes of -2.33, -3.48, and
-1.84 percentage points. Pairwise accuracy also decreased on every clip by
2.29, 3.12, and 2.61 points. Shuffled paths were worse still at 0.19693
macro top-1, but that control only shows that structured paths are less
destructive than random paths; it does not establish an advantage over the
existing stereo evidence.

Every advancement gate is false: fixed jets neither improve top-1 nor
pairwise accuracy on any clip, let alone by the required five points. The
exact GT-jet oracle has too little strict support to change this conclusion.
No jet module is implemented, no parameter or path-bank sweep is allowed,
and d8/d9 is not accessed for this candidate. Quadratic surface-hypothesis
transforms and PSF-commuted evidence remain unvalidated ideas rather than
fallbacks to be bundled onto a failed mechanism.

## 2026-07-28 — CUT3R direct transplant: rejected

The direct CUT3R replacement was implemented only after two hostile-review
refinement rounds and a preregistered spatial/state audit. Exact image
preprocessing, pixel-center coordinate transforms, common-valid masks,
attachment hooks, recurrent-state isolation, first-frame equivalence,
later-frame state dependence, checkpoint reload, and end-to-end backward
execution all passed. The negative result is therefore not explained by an
obvious preprocessing, geometry, or state-leak error.

On the fixed d3k3/d4k3/d5k1 development cohort, the fresh VDA reference reached
EPE 3.31362, widened VDA reached 3.13031, stateful CUT3R reached 3.71142, and
reset-history CUT3R reached 3.59879. The common-valid-ROI ordering is unchanged.
Stateful CUT3R is 12.00% worse than fresh VDA, loses on every held direction,
and is also worse than reset-history CUT3R by about 3.1%. Step-150 checkpoints
do not reverse the conclusion. A 10,000-sample clip bootstrap places the
stateful-vs-VDA EPE gain interval entirely below zero apart from negligible
tail probability.

The VDA reproducibility sentinel failed because the fresh training trajectory
drifted by 3.306% from its archived result. Re-evaluating the archived
checkpoint exactly reproduced the archived metric, so evaluator drift is
excluded. This limits confirmatory interpretation but cannot rescue CUT3R,
which loses badly to both native references.

The widened VDA number is not a clean width result. Repeated attachment groups
are function-equivalent only at initialization; AdamW updates them
independently, changing the effective summed learning rate and weight-decay
dynamics. It remains an optimization diagnostic, not a candidate contribution.

The independent result-to-claim audit returns `claim_supported = no` with 0.98
confidence. No more seeds, longer training, d6/d7 expansion, d8/d9 access,
alternate hooks, adapters, or hyperparameter rescue are permitted. The next
candidate must measure an endoscope-specific correspondence defect before
building a trainable module, starting with sequence-consistent residual
epipolar misalignment and falling back to binocular PSF asymmetry only if that
signal is absent.

## 2026-07-28 — Residual epipolar rotation: rejected at synthetic gate

Three hostile-review rounds converted the initial empirical vertical-field idea
into a physically constrained residual-rotation probe with exact pixel-center
intrinsics, forward/pullback homography conventions, two-dimensional profiling,
an independent gradient-ZNCC descriptor, separated temporal blocks, and
hierarchical sequence-block inference. The reviewer authorized only the
synthetic identifiability stage before any real-data measurement.

The coordinate implementation passes identity, horizontal-anchor jitter, and
analytic left/right swap checks. It nevertheless fails the decisive
image-domain injection recovery. For registered vertical magnitudes 0.25, 0.5,
and 1.0 input pixels, the allowed field RMSE values were 0.10, 0.15, and 0.25
pixels. Frozen SAV instead produced RMSE 0.261, 0.522, and 1.043 pixels in both
signs, corresponding to a zero fitted field. Independent quarter-resolution
gradient-ZNCC behaved similarly, recovering only negligible 0.03–0.086 pixel
field magnitude in a subset of the larger injections.

This means the registered frozen evidence cannot identify the subpixel
rotation that the proposed mechanism would need to estimate. Passing analytic
geometry does not rescue a failed descriptor-level recovery. Per the frozen
stop rule, no real d1/d2/d5 Phase-A run, no complete-SAV injection, no no-GT
estimator, no posterior marginalization, and no descriptor/scale/range sweep is
allowed. d8/d9 remains untouched. The next measured correspondence defect is
binocular PSF/MTF asymmetry.

## 2026-07-28 — Global one-sided frequency equalization: rejected

After two hostile-review rounds, the optics claim was reduced to a narrower
engineering question: can a fixed one-sided Gaussian action selected on source
blocks improve target-block correspondence evidence and beat shared/wrong-side
blur? The exact image-domain operator, nine-action bank, epsilon tie rule,
four-fold source-macro selection, cross-descriptor scoring, and synthetic gates
were frozen before results.

The first four asymmetric synthetic cases already fail the all-cases hard gate.
At sigma 1.0, the known-correspondence task saturates: ZNCC top-1 is
approximately 99.3–99.9% and SAV is 100%, so the source selector chooses
identity or a no-effect action and target gain is zero. At sigma 2.0, SAV
selection followed by ZNCC scoring correctly prefers the opposite camera and
recovers roughly 10.9–15.1 top-1 points. The reverse independent direction is
not corroborating: ZNCC selection followed by SAV scoring gains only
0.32–0.61 points and 0.16–0.32 pairwise points, far below the frozen 3/2-point
threshold. Some selected sigmas also exceed the allowed 0.5-pixel error.

Because every asymmetric magnitude and both descriptor directions were
required to pass, the symmetric, noise, resolution-degradation, raw-spectrum,
real d1/d2/d5, complete-SAV, and training stages are cancelled. No local sigma,
anisotropic kernel, new synthetic image, stronger degradation, descriptor, or
threshold rescue is permitted. This rejects only the fixed global isotropic
Gaussian frequency-equalization screen; it does not establish that physical
endoscope PSF/MTF asymmetry is absent. d8/d9 remains untouched.

## 2026-07-28 — Full VGGT direct transplant: rejected

Three hostile-review rounds froze a single fair path for the remaining full
offline VGGT hypothesis: exact official PIL preprocessing, full noncausal T=5
attention, the current 32-channel DPT pre-output tap, canonical 256x320
alignment, the released SAV stride-4 attachment, separate left/right calls,
and a corrected strict-cosine scorer. The final protocol was authorized at
9.63/10 before implementation.

All nine prelaunch checks pass. Checkpoint hashes, strict loads, hook
non-interference, wrapper equivalence, singleton repeatability, feature shape
and finiteness, and cross-call state isolation are verified. One official T=5
call peaks at 5.02 GiB on an A100. The tensor preprocessing analog exceeds its
diagnostic maximum-error tolerance, confirming why all scored inputs must use
the frozen official PIL path.

The corrected training-only screen decisively rejects the transplant. Macro
VDA top-1/pairwise are 21.6878%/66.5714%; full VGGT reaches only
5.1407%/51.9165%, and singleton VGGT reaches 5.6601%/52.5896%. Full loses both
primary metrics to VDA on all three sequences and all 12 windows. Its macro
deltas are -16.5471 and -14.6550 percentage points, versus required gains of
+5 and +3 points. All four advancement gates are false.

Independent result-to-claim review returns `claim_supported = no` with high
confidence and finds no scorer or manifest bug that permits recomputation.
The fixed-checkpoint, official-preprocess, current-tap, separate-view,
no-projector VGGT branch is closed without SAV integration, training, d8/d9
access, or post-result projector/tap/resolution rescue. This does not reject
all possible VGGT methods; it shows that a fourth generic latent transplant is
not a credible route to improved endoscopic stereo evidence.

## 2026-07-28 — FoundationStereo direct warm-start: rejected

The final mature-module composition screen used FoundationStereo-small as a
positive-disparity `[d,0]` initializer for only SAV's 12 fine-scale recurrent
updates. Native SAV, standalone Foundation, Foundation-to-SAV, and a detached
SAV-to-SAV self-warm-start control were frozen before evaluation. Strict
checkpoint loads, deterministic reload, sign and quarter-scale conventions,
masked-GT resizing, finite outputs, T=5 memory, and within-window TCE all
passed prelaunch audit.

Foundation-to-SAV reaches macro EPE `0.871061`, versus `0.828512` for native
SAV, and therefore worsens EPE by 5.14% instead of achieving the required 5%
gain. Bad-2 worsens from `13.2046%` to `13.9991%`, and TCE worsens from
`0.147146` to `0.196640` (33.64%). It is slightly better than native on d1
and effectively tied on d2, but worsens d5 by `0.130916` EPE.

The branch passes only three of five conjunctive gates: it beats the
self-warm-start on all three sequences and improves over standalone
Foundation, but fails the native-accuracy and temporal-quality gates.
Independent result-to-claim review returns `claim_supported = no` with high
confidence and independently reproduces every aggregation and gate decision.
No implementation or manifest bug permits recomputation. The fixed small
checkpoint, 32-update, canonical-resolution, SAV-12-fine direct composition
is closed without training, scaling, blending, confidence gating, or
iteration/resolution rescue.

## 2026-07-28 — DARES task-vector initialization: rejected

The exact DARES Vector-LoRA Q/V merge improves released SAV by 6.76% EPE on
the six-folder dataset2--7 validation pilot. After the same seed-0 500-step
adaptation used by the plain model, the actual dataset8/9 k0--3 protocol
reaches 1.522292 EPE versus 1.540592 for plain adaptation: a 1.19% gain.
Bad-2 improves 1.03% and depth MAE improves 0.75%, while DTCE worsens 0.047%.

This test is diagnostic only. The official DARES training split contains
dataset8/9 keyframes 1--4, overlapping six of the eight project test
sequences. Even with that leakage, the gain is small and does not improve
temporal consistency. The official-checkpoint graft is therefore invalid as
a thesis result and too weak to justify retraining the DARES task vector on a
clean split. The branch is closed; future backbone work must use weights whose
training data do not overlap dataset8/9.

## 2026-07-28 — DepthAnything-AC spatial-head splice: rejected

The official DepthAnything-AC ViT-S encoder is tensor-for-tensor identical to
the VDA-S encoder, so its only reusable contribution is the 64-tensor spatial
DPT head. Replacing those tensors while retaining VDA's temporal modules gives
5.397820 EPE after the seed-0 200-step pilot, versus 4.672383 for the matched
plain checkpoint (+15.53% worse). Bad-2 and depth MAE also worsen; DTCE improves
only 1.86%. EPE worsens on all three held clips, including +24.78% on d5k1.
The branch is closed without a 500-step run or dataset8/9 evaluation.

## 2026-07-28 — Metric VDA-S full-checkpoint replacement: rejected

The official Metric VDA-S checkpoint has the same 351 keys and tensor shapes
as the relative-depth VDA-S used by SAV, allowing an exact replacement without
new modules. Under the matched seed-0 200-step protocol, held-clip macro EPE
worsens from 4.672383 to 6.428706 (+37.59%), Bad-2 worsens 20.66%, depth MAE
worsens 42.36%, and DTCE worsens 0.12%. EPE worsens on d3k3, d4k3, and d5k1,
with +51.29% on d5k1. The branch is closed without dataset8/9 evaluation.

## 2026-07-28 — Relative VDA-Base full-backbone replacement: rejected

The later official VDA-Base release was connected through its trained 32-channel
pre-depth head tap, with no random adapter. After the matched seed-0 200-step
pilot, held-clip macro EPE is 487.659627 versus 4.672383 for VDA-S, and Bad-2
is effectively 100%. All three held clips collapse. The branch is closed
without scaling, projection, or dataset8/9 evaluation.

## 2026-07-28 — DA-V2 Metric Hypersim encoder graft: rejected

All 175 official Metric Hypersim ViT-S encoder tensors map exactly into the
VDA-S encoder, while the original VDA temporal DPT head is retained. After the
matched seed-0 200-step pilot, macro EPE worsens from 4.672383 to 6.387662
(+36.71%), Bad-2 worsens 14.79%, depth MAE worsens 58.34%, and DTCE worsens
9.99%. EPE worsens on all three held clips. The branch is closed without
dataset8/9 evaluation.

## 2026-07-28 — VDA temporal + DA-V2 static-head fusion: too small

The frozen official DA-V2-S spatial DPT head shares VDA's encoder pass and is
concatenated with the VDA temporal head; the existing SAV attachment is widened
from 32 to 64 inputs with symmetric initialization. The seed-0 200-step held
pilot improves macro EPE by 0.70%, Bad-2 by 0.43%, depth MAE by 4.04%, and DTCE
by 0.76%. The hard d5k1 clip improves 3.79% EPE and 9.73% MAE, but d3k3 and
d4k3 EPE worsen. The gain is below the 5% EPE gate, so no dataset8/9 evaluation
is authorized.

## 2026-07-28 — DA-V2 static-head replacement: rejected

Replacing the VDA temporal DPT head with the frozen official DA-V2-S spatial
DPT head keeps the native 32-channel SAV attachment unchanged. After the
matched seed-0 200-step pilot, macro EPE worsens 14.19%, Bad-2 worsens 4.78%,
depth MAE worsens 16.41%, and DTCE worsens 0.79%. All three held clips worsen,
including +24.81% EPE on d5k1. The branch is closed without dataset8/9
evaluation.

## 2026-07-28 — DEFOM-Stereo endoscopic fine-tuning: rejected

The released DEFOM-Stereo ViT-L models were fine-tuned directly on SCARED
datasets 1--7 while keeping the pretrained DA-V2 encoder and depth head frozen.
Four seed-0 200-step pilots compared Middlebury learning rates and a SceneFlow
initialization. The best held candidate, SceneFlow at 3e-5, improves EPE from
4.672383 to 3.991104 (-14.58%) and depth MAE by 18.36%; Middlebury at 3e-5
improves held EPE by 10.62%.

Neither gain transfers to the required dataset8/9 keyframes 0--3. Middlebury
reaches 1.661903 EPE and SceneFlow reaches 1.634539, both worse than the matched
SAV seed-0 result of 1.540592 by 7.87% and 6.10%, respectively. The SceneFlow
result is effectively the released DEFOM zero-shot operating point. Direct
DEFOM fine-tuning is therefore closed without longer schedules or more seeds.

## 2026-07-28 — Direct fine-tuning of mature stereo models: rejected

Three additional released stereo models were adapted on the same EndoDAV
datasets 1--7 split with seed 0 and 200 updates. Their pretrained foundation
branches were frozen where present, and only each model's released stereo and
refinement modules were trained. IGEV-Stereo reaches 7.068201 held EPE,
MonSter reaches 59.681147, and FoundationStereo reaches 41.456761, versus
4.672383 for the matched SAV pilot. MonSter and FoundationStereo both collapse
on the difficult d4k3/d5k1 clips. None advances to dataset8/9.

The official SceneFlow-trained Stereo Anywhere model was then tested zero-shot
before any adaptation. Its mature DA-V2 monocular/stereo volume fusion reaches
7.661297 held EPE, 57.19% Bad-2, 4.928409 mm depth MAE, and 2.431023 mm DTCE.
It is competitive only on easy d3k3 and fails on d4k3/d5k1, so whole-model
fine-tuning is not authorized. The remaining useful object from this family is
the released monocular cost-volume aggregation/truncation mechanism, which can
be screened inside the stronger SAV/VDA pipeline without replacing its video
backbone.

## 2026-07-29 — VDA-Large and VDA temporal-head adaptation: rejected

The official VDA-Large backbone was connected through its trained 128-to-32
pre-depth projection and screened with four seed-0, 200-step learning rates.
All variants collapsed on held d5k1: EPE was 516.67--573.91 px versus 5.63184
for matched VDA-S SAV. Even a held-GT oracle scalar left at least 27.32 px EPE,
so this is not a recoverable scale mismatch.

Freezing the VDA-S DINO encoder while jointly adapting its official temporal
DPT head and SAV core produced a genuine held gain. The best seed-0 checkpoint
improved d3k3/d4k3/d5k1 EPE from 3.61261 to 3.11047 macro (-13.90%), with all
three clips improving. It did not transfer: dataset8/9 k0--3 EPE worsened from
1.54059 to 1.60475. WiSE-FT-style checkpoint interpolation also failed
(alpha=0.25: 1.62923 EPE). A held-selected 25% output ensemble reduced held EPE
by 5.34% but still worsened test EPE to 1.54928; only DTCE improved slightly,
from 0.77886 to 0.77745 mm. The VDA-head mode is therefore removed rather than
retained as a thesis method.

## 2026-07-29 — Post-VDA pretrained prior modules: rejected

Official Prompt Depth Anything-L, Any2Full-S/L, Depth Anything 3, and ViGeo1.1
were screened as frozen refiners or geometry priors on dataset8/9 keyframes
0--3 using the current paired-clean SAV prediction as the metric prompt.
PromptDA-L improves the four representative clips by only 0.10% at a 5%
output weight. Any2Full-S improves them by 0.82%; the stronger Any2Full-L
reaches 0.96% on those clips, but only 0.51% on all eight clips
(1.540588 to 1.532683 EPE at a 50% output weight). Its gains concentrate on
d9k2 while d9k1 and d9k3 worsen. DA3 stereo-pair geometry and ViGeo1.1 video
geometry remain above 7 px EPE even after GT-oracle affine alignment on d9k3,
so their spatial shape is not useful for SAV refinement. None meets the
accuracy gate, and no learned gate is added.

Four VDA attention LoRA pilots (ranks 4, 8, and 16; 200 steps on datasets 1--5)
also fail the direct dataset8/9 selection requested for this phase. Their EPE
is 1.618--1.669 versus 1.540588 for paired-clean SAV, and every positive
output-interpolation weight is worse than the baseline. The LoRA and frozen
prior branches are closed without longer training or multi-seed expansion.

The exact EndoDAV spatial placement was also tested separately: LoRA was moved
from VDA attention to all 24 DINO MLP fc1/fc2 layers, with the official
alpha=2r scaling. Ranks 4, 8, and 16 at 200 steps reach 1.618--1.665 EPE on
the same eight clips. Every positive interpolation weight again loses to
paired-clean SAV, so EndoDAV-style MLP LoRA is also rejected.

## 2026-07-29 — Matched VDA adaptation and newer stereo models: rejected

The earlier LoRA screen used less data and froze most of the SAV core, so a
matched correction was run from the same 500-step paired-clean checkpoint.
All variants used datasets 1--7, seed 0, 200 additional FP32 updates, and the
same 224x448 crop. Continued full-core training reaches 1.533360 EPE on the
eight dataset8/9 clips. Joint core plus attention LoRA reaches 1.532893, and
joint core plus EndoDAV-style MLP LoRA reaches 1.527858. Blending the two MLP
learning rates reaches 1.525722. This is a real improvement over the original
1.540588 baseline, but only 0.50% beyond the matched continued-training
control, so it is not retained as a thesis contribution.

The released Stereo Anywhere monocular truncation was also recovered from the
experiment archive rather than rerun. Direct truncation, module-aware
fine-tuning, and left-right consistency gating reach 1.610901, 1.601498, and
1.611591 EPE, respectively, versus 1.540588. Its official binary local-order
update modulator also worsens the screening clips for every positive strength.

Two newer released stereo models were then screened with their official
generalization checkpoints. WAFT-Stereo reaches 1.864209 EPE; all eight clips
worsen, and interpolation with SAV is strictly monotonic, with the optimum at
zero WAFT weight. GeoViT is a direct realization of the video-foundation-model
stereo hypothesis, but its SceneFlow checkpoint reaches 48.17635 EPE on the
first d9k3 frame. Even a prohibited GT-oracle affine calibration leaves
19.32169 EPE, demonstrating unusable local geometry rather than a scale-only
error. Neither model proceeds to SCARED fine-tuning.

## 2026-07-29 — VDA promotion and macro/large-disparity screen

The large-disparity premise is present but concentrated. Across the first 20
frames of dataset8/9 keyframes 0--3, valid GT disparity has p99=182.34 px and
only 0.64% of pixels exceed 192 px. The difficult d9k3 clip has p95=194.70 px
and 5.77% above 192 px. FOSSA is not applicable because its released model
requires a multi-focus stack, which fixed-focus SCARED video does not provide.

Four released stereo systems were evaluated directly on all eight required
clips after seed-0, 200-step adaptation on datasets 1--7 where training code
was available. FoundationStereo changes from 1.621699 to 1.860430 EPE,
IGEV-Stereo from 1.639078 to 1.715505, and MONSter from 1.795075 to 1.782002.
Official S2M2-XL at native 1280x1024 resolution reaches 2.278194 zero-shot EPE.
All are worse than SAV and are rejected. S2M2 also reaches 4.443403 on d8k1,
showing that unrestricted global matching does not by itself solve endoscopic
photometric ambiguity.

The matched VDA/SAV promotion uses the same paired-clean 500-step checkpoint,
datasets 1--7, seed 0, FP32, and 224x448 crops. Continued full-core training
for 500 updates reaches 1.507658 EPE, versus 1.540588 before continuation and
1.533360 after 200 updates. Joint MLP LoRA reaches 1.515435 at 3e-5 and
1.530776 at 1e-5. Both output blends are monotonic with their optimum at pure
full-core control, so the LoRA mechanism is rejected rather than credited for
the gain. The control's per-clip EPE is 0.861194, 1.289621, 1.305445,
0.958238, 1.580612, 1.108834, 1.727613, and 3.229704.

Existing disparity-tail reweighting was also tested at weights 0.1 and 1.0.
It reaches 1.526382 and 1.524180 EPE, respectively, and remains clearly worse
than full-core continuation. The best retained checkpoint for this round is
`checkpoints/vda_lora_promotion/control_fp32_224_lr3e5_500/model_000500.pth`;
its d9k3 GT>192-px EPE is 2.017763.

## 2026-07-29 — Released large-disparity/video modules and resolution routing

Official IGEV++, BiDA Stereo, D-FUSE, NMRF, Selective-Stereo, MoCha-Stereo,
RobIA, and Stereo Anywhere confidence were screened against the promoted SAV
checkpoint. None replaces SAV zero-shot. Fine-tuning only D-FUSE's released
refinement head for 200 seed-0 updates also fails: the best pilot reaches
0.885409/3.417240 EPE on d8k0/d9k3, versus SAV's 0.861194/3.229704.
Official learned confidences from D-FUSE and Stereo Anywhere have near-random
AUC (0.503--0.521) for deciding whether their prediction beats SAV, so
cross-model confidence routing is rejected.

The error source is not just disparity-range truncation. On d9k3, GT disparity
above 192 px accounts for 5.78% of pixels and only 3.61% of absolute error;
the 64--192 px region contributes 95.18%. Continuing full-core training from
the promoted checkpoint is also saturated: the next 500 updates reach
1.541364 macro EPE. Increasing inference height from 512 to 640 worsens d9k3
from 3.229704 to 3.308389.

Reducing inference height to 384 gives 1.499831 macro EPE and improves d9k3
to 3.123817. A GT-free clip rule based on the 512-height prediction selects
384 only when predicted disparity p95 exceeds 192 px; only d9k3 is selected.
This gives 1.494422 macro EPE. Applying the official SceneFlow stabilizer to
all eight height-384 clips gives 1.498338, confirming that its small temporal
gain composes with the scale change but that uniform downscaling is suboptimal.
Applying the official SceneFlow BiDAStabilizer after the selected-resolution
SAV prediction further reaches
**1.492855 macro EPE**. Per-clip EPE is 0.860975, 1.287570, 1.306337,
0.950784, 1.580395, 1.100057, 1.721073, and 3.135645. This is 0.982% below
the promoted checkpoint and 3.098% below the original 1.540588 baseline.
The improvement is modest but measured on all eight required clips and uses
only a transparent large-disparity scale rule plus a released video stabilizer.

## 2026-07-30 — Disparity-regime routing with released geometry modules

The strongest benchmark-development result is a disparity-regime conditional
composition. The promoted SAV prediction at height 512 supplies a GT-free clip
statistic. Clips with predicted disparity p95 above 192 px use a large-disparity
expert obtained by continuing the promoted checkpoint for 100 seed-0 updates
on datasets 1--7 with 256x512 crops; this branch runs at height 224 with two
recurrent updates. The other clips retain height-512 SAV followed by the
official SceneFlow BiDAStabilizer. A fixed SuperPoint+LightGlue sparse stereo
fit then applies one robust affine disparity calibration per clip without
reading GT.

This route reaches **1.412392 macro EPE** on all eight dataset8/9 clips. Its
per-clip EPE is 0.869625, 1.066230, 1.301418, 0.958353, 1.566256, 1.058500,
1.861054, and 2.617698. This is 8.321% below the original 1.540588 baseline and
6.319% below the promoted 1.507658 checkpoint. The difficult d9k3 branch has
strict same-setting controls: the promoted checkpoint at height 224/two updates
reaches 2.844029 raw and 2.731841 after the frozen LightGlue calibration,
whereas the large-crop continuation reaches 2.663045 raw and 2.617698 after
calibration. Thus the training change contributes 6.364% before calibration
and 4.178% after calibration rather than merely benefiting from scale or early
exit. Step 50 reaches 2.710767, so step 100 is retained.
Blending 10%, 25%, or 50% of the matched promoted-checkpoint prediction gives
2.670407, 2.685942, and 2.723898, confirming that the pure expert is the
endpoint optimum.

Several direct released-module alternatives were rejected. Fast
FoundationStereo reaches 1.622371 standalone; its warm start, global blend,
and Census/ZNCC selector all worsen SAV. Fine-tuning the official
BiDAStabilizer worsens its frozen counterpart. Spatial LightGlue corrections,
global high-resolution checkpoint replacement, lower learning rates, WiSE-FT,
and longer recurrent inference also regress. Training only on the eight
datasets1--7 clips with the largest prediction p95 is especially harmful:
d9k3 reaches 3.205606, 20.37% worse than the retained expert. The selected
method therefore uses broad adaptation data and specializes only at inference.

Dataset8/9 was explicitly used for benchmark-development selection in this
round, so 1.412392 is not an untouched-test estimate. The defensible thesis
claim is the measured development gain and the controlled mechanism evidence;
external-dataset or held-out validation is still required before claiming
generalization or state of the art.

## 2026-07-30 — High-performance SAV + RRESM target-development result

At the locked height-512, 20-update protocol, a seed-0 SAV checkpoint soup
followed by the published RRESM WTRefine head reaches **1.239671 EPE,
40.723895 Bad1, and 15.696180 Bad2** on all eight dataset8/9 clips. Relative
to promoted SAV (1.507658/46.125963/19.292084), the improvements are
17.775%/11.712%/18.639%; seven of eight clips improve all three metrics.
The final 12,161-parameter wavelet head is a single checkpoint obtained by
averaging two 2000-step endpoints, not an output ensemble.

This is same-data target development: dataset8/9 labels were used for training
and model selection. Result-to-claim review therefore rates the accuracy result
7/10 but doctoral originality 2/10 (`claim_supported: partial`, high
confidence). The effective wavelet component is published prior work, and
checkpoint averaging is conventional. The dynamic-support two-hot convex-mask
candidate was also rejected: its matched control is
1.331054/44.260940/17.648132, while the proposed supervision worsens it to
1.344700/44.681508/17.914022. It must not be presented as a contribution.

The supported claim is limited to a strong empirical SCARED target-adaptation
result. A doctoral-method claim still requires a non-reducible original
mechanism, causal isolation from published refinement/averaging, and evaluation
on data fully excluded from training and selection.

## 2026-07-31 — PPMStereo establishes the new accuracy backbone

Official PPMStereo zero-shot inference was evaluated on all eight dataset6/7
validation clips (20 frames each, height 512, 20 recurrent updates). It reaches
**1.85569 EPE, 20.94244% Bad2, and 1.08261 mm DTCE**, versus official MoCha at
2.56206 EPE, 37.75632% Bad2, and 1.36794 mm DTCE. The relative improvements
are 27.6%, 44.5%, and 20.9%, respectively. This is the first accuracy gain of
the required magnitude, but it is an existing model and therefore establishes
the backbone rather than our contribution. Dataset8/9 was not accessed.

The default model uses a non-causal 20-frame window. Reducing the window to
four frames changes d7k3 EPE only from 5.87918 to 5.91737 (+0.65%), showing
that most of the accuracy survives with about one frame of look-ahead, although
runtime remains far from real time. Direct source-only fine-tuning produced no
meaningful gain. Initializing PPMStereo refinement from MoCha disparity also
failed on d7k3 (5.96684 EPE and 48.83669% Bad2), so external-flow anchoring is
closed. The next mechanism test is causal teacher-to-student memory adaptation,
not another output fusion or LoRA branch.

## 2026-07-31 — Causal kinematic metric memory

A pose-aware metric memory was tested without training or dataset8/9 access.
An anchor disparity is converted to metric 3D with the calibrated stereo
projection, transformed by the recorded robot camera poses, and rendered into
each later rectified view with a z-buffer. The current stereo prediction fills
disocclusions. The identity-pose control uses the same anchor and renderer but
removes motion.

With PPMStereo predictions, correct-pose memory reduces the dataset6/7
20-frame macro metrics from **1.85569 to 1.36418 EPE** (-26.5%), **20.942% to
10.128% Bad2** (-51.6%), and **1.46467 to 1.08948 mm depth MAE** (-25.6%).
All eight clips improve EPE, Bad2, and MAE. Identity pose instead gives
3.98298 EPE and 43.466% Bad2, showing that copying the anchor is not the
source of the gain. A deterministic pose drift reaching 0.1 degrees and
0.5 mm at the last frame retains 87.6% of the EPE gain in the worse direction
(1.42538 EPE); the opposite direction gives 1.39322 EPE.

The strongest result uses the released PromptStereo Unlimited-576 model as a
strictly framewise, natural-image-pretrained stereo observation. Kinematic
memory reduces its dataset6/7 macro metrics from **1.88794 to 1.35867 EPE**
(-28.0%), **21.157% to 9.409% Bad2** (-55.5%), and **1.45801 to 1.08710 mm
depth MAE** (-25.4%). EPE improves on 7/8 clips and Bad2/MAE on 8/8. It also
slightly exceeds the non-causal PPMStereo-memory result in EPE, Bad2, and MAE,
so the gain cannot be attributed to PPMStereo seeing future frames.

The full 20-frame source evaluation resolves the preliminary five-frame
failure. SCARED-C independently excludes datasets4/5 because the original
release has known calibration errors. On the ten selected clips from the
officially valid datasets1--3, PromptStereo-to-memory changes EPE from
**1.7761 to 1.2049** (-32.2%), Bad2 by -50.5%, and metric depth MAE by
-31.5%; EPE and Bad2 improve on 10/10 clips and MAE on 9/10. Combining these
with datasets6/7 gives 18 valid clips: **1.82583 to 1.27322 EPE** (-30.3%),
**24.709% to 11.761% Bad2** (-52.4%), **1.50156 to 1.06796 mm MAE**
(-28.9%), and **0.90877 to 0.85005 mm DTCE** (-6.5%). EPE improves on 17/18
clips, Bad2 on 18/18, and MAE on 17/18.

Datasets4/5 remain fully disclosed as a calibration-failure stress test. On
all 16 dataset1--5 clips, including the six invalid-calibration clips, macro
EPE changes only from 9.579 to 9.144 (-4.5%), despite 13/16 clip wins; the
heavy failures are concentrated in datasets4/5. This is evidence that the
method requires valid calibration, not evidence for general robustness to
arbitrary calibration failure.

The mechanism controls are decisive. Identity poses give 3.9830 EPE and
43.47% Bad2; reversing the true pose sequence while preserving its pose set
and magnitude gives 4.2444 EPE and 42.67% Bad2, versus 1.3587 and 9.41% with
the correct temporal correspondence. A deterministic drift accumulating to
0.1 degrees and 0.5 mm at frame 19 retains 87.6% of the EPE gain in the worse
direction. Conversely, anchors at frames 5, 10, and 15 improve their suffix
EPE by only 10.8%, 5.4%, and 3.6%; five- and ten-frame rolling refresh reach
only 1.78554 and 1.69825 EPE; causal multi-anchor median fusion reaches
1.54605 EPE.

The Round 4 reviewer rates the metric evidence 8/10 and the doctoral
contribution 6/10: sufficient for one core PhD thesis chapter, but still a
top-venue Weak Reject because the operations remain close to classic metric
lifting, SE(3) reprojection, z-buffering, and hole filling. The defensible
claim is that accurate robot kinematics can convert natural-image-pretrained
single-frame metric stereo into substantially more robust endoscopic temporal
depth. The remaining blockers before dataset8/9 are same-input classical
geometry baselines, an independent direct-rendered label pipeline, measured
streaming cost, and a frozen final protocol. Dataset8/9 remains untouched.

The post-review result-to-claim gate returns `partial` with high confidence.
It confirms the narrow calibration-dependent SCARED claim but explicitly
rejects, pending new evidence, claims of superiority to classical pose-aware
fusion, general non-rigid reliability, real-time operation, or a novel surface
representation.

## 2026-07-31 — Same-input classical geometry baselines

The reviewer-requested pose-aware comparisons were run on all eight
datasets6/7 clips with identical PPMStereo predictions, poses, calibration,
20-frame protocol, and no innovation gate. PPMStereo itself reaches 1.85569
EPE, 20.94244% Bad2, and 1.08261 mm DTCE. Fixed-anchor KMM reaches
**1.36418/10.12774%/1.03464 mm**, versus previous-frame recursive warp at
1.45788/10.93670%/1.04038 mm, a ten-frame rolling keyframe at
1.60426/16.38606%/1.05837 mm, and a minimal accumulated surfel point map at
1.56036/14.48682%/1.04699 mm.

Thus the fixed reliable metric anchor is empirically stronger than repeatedly
writing biased new observations: previous-frame recursion accumulates
resampling error, rolling refresh replaces a good anchor with worse current
predictions, and the simple surfel map inherits inconsistent surfaces and
nearest-depth bias. This closes the unfair-baseline objection for the SCARED
result, but it does not make fixed keyframe reprojection algorithmically novel.

An independent direct-rendered static stereo pilot was also constructed from
an EndoSLAM anatomy mesh with synchronized 4.4 mm stereo, known poses, and
per-frame z-depth generated by the renderer rather than keyframe reprojection.
PromptStereo is already strong at 0.45799 EPE and 0.61498 mm MAE. Direct
fixed-anchor overwrite slightly worsens it to 0.47501/0.67614, while a
predeclared equal-variance average reaches 0.44252 EPE (-3.4%) but 0.62284 mm
MAE (+1.3%). It therefore fails the 10% EPE-and-MAE gate and is retained as a
negative result, not external confirmation.

## 2026-07-31 — Cross-model persistence pilot

On the eight datasets6/7 clips, a PromptStereo fixed anchor remains the
strongest single-model anchor at 1.35867 EPE, 9.409% Bad2, and 1.08710 mm
MAE. Replacing it with a PromptStereo/PPMStereo mean metric-depth anchor
improves EPE to 1.32409 and MAE to 1.05104 mm, but does not improve Bad2.
Carrying the zero-training cross-model agreement
`2 min(z_prompt, z_ppm) / (z_prompt + z_ppm)` with the stored points and using
it to blend persistent and current observations gives the current pilot best:
**1.32218 EPE, 9.43159% Bad2, 1.04874 mm MAE, and 1.03636 mm DTCE**.
The EPE/MAE gain over the fixed PromptStereo anchor is real but small, while
Bad2 is slightly worse, so this is a useful mechanism candidate rather than a
doctoral-level breakthrough.

A temporal median of current PromptStereo, persistent PromptStereo, and
persistent PPMStereo reaches 1.32771 EPE, 9.60543% Bad2, and 1.05174 mm MAE,
and is rejected. On the independently rendered 5 mm non-rigid sequence,
fixed-anchor propagation fails badly (1.40902 EPE versus 0.46167 framewise);
equal fusion, previous-frame recursion, a GT-depth anchor, and ray-constrained
correction also fail. This establishes that rigid persistence must be gated
by deformation evidence rather than advertised as generally non-rigid.

On the target-developed SCARED d8/d9 cohort, frozen SAV-soup plus RRESM
reaches 1.23967 EPE, 15.6962% Bad2, and 1.23013 mm metric MAE. Strict-causal
fixed-anchor KMM with a shared 0.75 innovation scale improves this to
**1.05334 EPE, 11.1130% Bad2, 1.06233 mm MAE, and 0.74584 mm DTCE**, with
EPE, Bad2, and MAE improving on all 8 clips. The strongest same-input
pose-aware control is rolling-keyframe fusion at 1.15585/13.5781%/1.16191,
so fixed-anchor KMM retains an 8.9%/18.2%/8.6% advantage. Prompt/RRESM
cross-model anchoring is rejected at 1.12574 EPE.

Result-to-claim verdict: the calibrated, mostly-rigid SCARED development-cohort
claim is supported with high confidence; a general endoscopic-video,
cross-system, non-rigid, or real-time claim remains partial pending an
independent calibrated cohort and measured streaming latency.

A frozen four-sequence `data_240316_nerf_pGT` pilot at baseline 0.100 does not
provide independent confirmation. RRESM prediction/provided-disparity median
ratios vary from 2.76 to 3.14 across sequences, and fixed 2.25/2.479 label
rescaling still leaves roughly 94--95% Bad2. Label-free right-to-left
photometric warping improves strongly on two sequences and degrades on two,
so it is mixed rather than confirmatory. Matching `poses_render.npy` files
exist for all 47 sequences and are consistent with OpenGL camera-to-world
poses, but the effective intrinsics after the undocumented 1352x1080 to
roughly 1222x577 render crop/resize are unavailable. Private pose-KMM and
metric claims remain blocked until that image-domain calibration is recovered.

## 2026-07-31 — CUDA deployment and accuracy/speed operating points

The fixed-anchor renderer was fused into one Triton CUDA projection/z-buffer
kernel without changing the KMM geometry or 0.75 update scale. On all eight
d8/d9 development clips, the CUDA implementation reaches **1.05332 EPE,
11.11371% Bad2, 1.06233 mm metric MAE, and 0.74582 mm DTCE**, matching the
frozen CPU result within evaluation noise. Per-clip KMM processing throughput
at native 1280x1024 disparity resolution is 20.80--26.46 FPS, with a
22.65 FPS macro average. The loop includes RAM prediction input, CUDA
projection/fusion, device-to-host output, and RAM output saving.

This establishes real-time KMM module throughput, not end-to-end high-accuracy
throughput. The frozen PromptStereo 512/576/32 backbone produces one frame
about every 0.40 seconds after loading, or roughly 2.5 FPS. It would therefore
be incorrect to call the 1.0533-EPE pipeline real-time.

A deployment control runs RRESM only on frame 0, holds that observation for
uncovered pixels, and uses CUDA KMM thereafter. It reaches **1.34251 EPE,
16.54656% Bad2, 1.24007 mm metric MAE, and 0.74142 mm DTCE** at **18.52 FPS**
under a conservative four-GPU concurrent benchmark. This is 15.7% lower EPE
than raw PromptStereo (1.59343), but is weaker than both per-frame RRESM and
the high-accuracy KMM result. The thesis should therefore report two honest
operating points: high accuracy at 1.0533 EPE, and initialized streaming at
1.3425 EPE/18.52 FPS.

## 2026-07-31 — Frozen refresh protocol on datasets6/7

Without reading datasets8/9, the frozen natural-image-pretrained
PromptStereo Unlimited-576 baseline reaches 1.88794 EPE, 21.1581% Bad2,
1.45797 mm MAE, and 1.15653 mm DTCE across the eight datasets6/7 clips.
Fixed-anchor KMM at the predeclared full update (`alpha=1.0`) reaches
1.35783/9.3981%/1.08660/1.05324 when PromptStereo is refreshed every frame.

Running PromptStereo only for the first observation of each 20-frame clip
reaches **1.37482 EPE, 9.4428% Bad2, 1.09725 mm MAE, and 1.05509 mm DTCE**.
This improves the framewise baseline by 27.18% EPE, 55.37% Bad2, 24.74% MAE,
and 8.77% DTCE, while losing only 1.25% EPE relative to per-frame KMM.
Bad2 and MAE improve on 8/8 clips and EPE on 7/8.

Single-GPU local-input timing is 2.20 FPS for PromptStereo and 14.40 FPS for
KMM, yielding 10.85 FPS calculated local-compute throughput when one neural
observation is amortized over 20 KMM outputs. This is not an end-to-end
real-time claim. Datasets6/7 have historical development exposure, so the
result is a cross-development-subset replication rather than a held-out test.

## 2026-07-31 — Full-sequence anchor-age stress test

The frozen one-observation KMM protocol was extended from 20 frames to all
8,713 available datasets6/7 frames. Predictions were saved every 25 frames
and matched to GT by their true frame indices. Across the eight clips, the
fixed frame-0 anchor reaches 4.67820 EPE, 25.6264% Bad2, and 3.07568 mm MAE,
versus 26.66565/92.4689%/23.76071 for holding the frame-0 disparity without
pose propagation. Geometry therefore remains essential over long horizons,
but absolute KMM EPE increases with anchor age: 1.9159 at offsets 0--99,
3.0711 at 100--249, 4.2500 at 250--499, 4.9237 at 500--999, and 7.6818
beyond 1,000 frames.

A predeclared 100-frame periodic PromptStereo refresh is a negative result.
It worsens macro EPE from 4.67820 to 6.16751, Bad2 from 25.6264% to 53.0793%,
and MAE from 3.07568 to 4.69187 mm. Raw PromptStereo at the 90 refresh frames
itself degrades from 1.0536 EPE at offset 0 to 3.5401 at 100--249 and 5.0289
at 500--999. Blindly replacing a reliable metric anchor with later difficult
observations therefore writes large stereo errors into memory. This supports
reliability-gated refresh rather than fixed-period rolling updates.

## 2026-07-31 — Matched targets identify the useful memory/fallback split

The strict-review multi-origin protocol is complete on the 13 feasible
long sequences from valid-calibration datasets1--3 and datasets6--7, without
opening datasets8/9. At identical targets, frame-0 KMM with current PromptStereo
only in z-buffer holes reaches 7.60255 EPE, 27.4678% Bad2, and 3.03156 mm MAE,
improving raw target PromptStereo by 21.60%, 44.98%, and 50.79%. It improves
EPE/MAE on 10/13 clips and Bad2 on 12/13.

The main long-horizon failure is now localized: later-anchor propagated-region
EPE is far below its uncovered stale-fallback EPE, while fallback EPE rises
from 17.74 at horizon 25 to 35.03 at horizon 500. Current-frame hole filling
helps materially, but later fresh anchors still fail to beat the persistent
frame-0 memory.

The one preregistered label-free refresh attempt, median grayscale ZNCC with a
5x5 window, fails on its d1--d3 development cohort and is closed. It is not
replaced by a tuned threshold. The evidence strengthens the fixed reliable
anchor mechanism but does not solve reliable memory refresh or establish an
8/10 doctoral centerpiece.

PromptStereo's native learned confidence was then tested as the sole
non-photometric refresh rule: accept an origin only when its mean confidence
exceeds frame 0. It fails all d1--d3 development metrics (+2.06% EPE,
+23.72% Bad2, +5.60% MAE) and is closed without threshold rescue.

Common-support evaluation removes the horizon-dependent visibility objection.
On the 35.55% support intersection, fixed-current KMM is
2.01369/22.4716%/1.97639, versus 4.12659/47.3271%/4.84871 for raw PromptStereo
and 4.19882/4.16906/3.28267/3.09787 EPE for matched fresh origins at
25/100/250/500 frames. Dataset-then-clip intervals exclude zero for Bad2 and
MAE but still not EPE. These results strengthen the fixed-anchor empirical
finding without supplying the missing original refresh mechanism.

## 2026-07-31 - Source-only PromptStereo adaptation is closed

The released PromptStereo Unlimited-576 model was adapted for 100 seed-0
updates using only the first 20 frames of datasets1--3. Four matched pilots
trained the recurrent refiner, the stereo core, the stereo core with
large-disparity weighting, or the full model. On the training cohort all
variants improved modestly, with at most 2.46% EPE, 5.12% Bad2, or 2.61%
metric-MAE improvement.

Frozen evaluation on all eight datasets6/7 clips rejects transfer. The exact
zero-shot reference is 1.88794 EPE, 21.1602% Bad2, and 1.45797 mm MAE.
Refiner-only adaptation degrades all three metrics by 5.63--7.37%; both stereo
core variants degrade them by 1.05--1.34%. Low-rate full-model adaptation is
effectively tied at 1.88703/21.1253%/1.45902, improving EPE by only 0.05% and
Bad2 by 0.16% while worsening MAE by 0.07%, with only 2/8 MAE clip wins.
Longer training and learning-rate rescue are not pursued. The next estimator
pilot uses SLAM3R local-to-world pointmaps as a learned deformation model and
grounds them metrically with a frame-0 stereo observation.

## 2026-07-31 - SLAM3R and optimal-transport pilots

The released SLAM3R Image-to-Points and Local-to-World checkpoints were run
without endoscopic fine-tuning on the first 20 frames of all 19 datasets1--3
and datasets6--7 clips. Their registered pointmaps were metrically grounded
from frame 0 using the PromptStereo pointmap and the official SCARED camera
poses. Direct replacement, convex blending, global one-dimensional
Wasserstein depth transport, and blockwise monotone transport were rejected:
they either degraded both development and replication clips or yielded only a
0.3% development EPE change while worsening Bad2. Existing stereo work already
uses optimal transport for correspondence, so transport alone is not a novelty
claim.

The metrically grounded SLAM3R candidate does contain complementary pixels:
its endpoint oracle improves PromptStereo EPE by 16.6% on datasets1--3 and
13.3% on datasets6/7. A seed-0, roughly 30k-parameter spatial reliability head
trained only on datasets1--3 improves that training cohort by 3.03% EPE, but
degrades frozen datasets6/7 by 2.46% EPE, 3.57% Bad2, and 2.47% MAE. The
direct SLAM3R fusion branch is therefore closed rather than tuned on the
replication cohort.

## 2026-07-31 - Source-developed KMM replication and deformation gate

Using the same full-update fixed-anchor KMM on all 11 datasets1--3 clips gives
1.17802 EPE, 13.2538% Bad2, and 1.07780 mm MAE, improving framewise
PromptStereo by 30.60%, 48.94%, and 28.62%. With the protocol unchanged, the
eight datasets6/7 clips reach **1.35822 EPE, 9.39751% Bad2, and 1.08676 mm
MAE**, improving the framewise reference by **28.06%, 55.59%, and 25.46%**.
Bad2 and MAE improve on 8/8 replication clips and EPE on 7/8.

One final seed-0 reliability head started from KMM and used RGB, current/KMM
disagreement, registered SLAM3R confidence, and metrically grounded SLAM3R
deformation residual. It fails the frozen gate: datasets6/7 become
1.36233/9.66874%/1.09055, regressions of 0.30% EPE, 2.89% Bad2, and 0.35% MAE
relative to KMM. The same regression occurs on datasets1--3. This head is
closed without a hyperparameter rescue. The supported result remains the
simple pose-conditioned metric memory, not a claimed SLAM3R or transport gain.
Datasets8/9 were not read during any experiment in this section.

## 2026-08-01 - CoTracker3 residual-deformation KMM is closed

Following strict review, one predeclared zero-training mechanism retained KMM
metric depth but displaced each projected anchor point by the difference
between official online CoTracker3 tracks and the calibrated rigid projection.
A fixed 32x32 first-frame grid supplied 1,024 joint tracks; the released
visibility prediction attenuated invalid residuals, and bilinear interpolation
mapped residual motion back to the dense anchor. Current PromptStereo remained
the disocclusion fallback. No residual scale, grid size, threshold, or model
weight was selected from labels.

The datasets1--3 development gate fails decisively. Fixed-anchor KMM is
1.17802 EPE, 13.2538% Bad2, and 1.07780 mm MAE, whereas residual-deformation
KMM is 1.39182/18.7303%/1.34786. These are regressions of 18.15% EPE, 41.32%
Bad2, and 25.06% MAE; only 1/11 clips improves EPE and 2/11 improve Bad2 or
MAE. The tracker itself processes the 20-frame clips at roughly 14.5--24 FPS,
but the current unoptimized dense residual interpolation reduces the KMM stage
to roughly 3.4--4.4 FPS. Since accuracy fails before deployment optimization,
the branch is closed without datasets6/7 or datasets8/9 evaluation.

This negative result rejects the simple additive decomposition
`observed track = rigid camera flow + useful tissue residual` as a deployable
correction on these SCARED clips. The rigid pose projection remains more
accurate than directly injecting a generic point tracker's residual.

## 2026-08-01 - Metric Anything direct graft is closed

The released 876.66M-parameter Metric Anything depth-map student was evaluated
with the true rectified SCARED focal length and no endoscopic training. Depth
was converted from meters to the millimetre convention of the SCARED stereo
calibration before computing disparity. On the first 20 frames of all 11
datasets1--3 clips, its prompt-free output reaches 63.57675 EPE, 99.9999% Bad2,
and 528.6799 mm MAE, versus KMM at 1.17802/13.2538%/1.07780. The raw prediction
has an approximately 6.5--17.6x clip-dependent disparity scale error.

A label-free sparse metric calibration used the median KMM-to-Metric-Anything
disparity ratio on projected pixels independently in each frame. Even after
this correction the monocular branch is 9.53504 EPE, 81.7954% Bad2, and
9.09342 mm MAE. KMM projection modifies 99.998% or more pixels in these short
clips, leaving essentially no disocclusion area for the calibrated foundation
prior; replacing the remaining pixels changes KMM by less than 0.003% and
slightly worsens every aggregate metric.

The fixed, label-free ZNCC-window-5 selector was stopped after its predeclared
two-clip sentinel. On d3k3/d3k4 it selects Metric Anything at roughly 19% of
pixels and degrades KMM from 0.94426 to 2.89894 EPE. This confirms that
stereo-photometric energy is not a reliable selector for the monocular branch
under endoscopic non-Lambertian appearance. The released model also runs at
only 0.414 FPS on an A100. The direct Metric Anything graft, its scale-only
calibration, its KMM fallback, and the photometric selector are closed without
datasets6--9 evaluation.

The paper's sparse-prompt teacher remains conceptually relevant, but that
checkpoint and inference path are not publicly released. The next direct
foundation-model test is MapAnything, whose released model natively accepts
images, calibration, metric depth, and camera poses in a single forward pass.

## 2026-08-01 - MapAnything metric-video graft is closed

The released 3DV 2026 MapAnything model was tested through its native
multi-modal interface using rectified left RGB, `P1` intrinsics, official
SCARED poses converted to rectified OpenCV cam2world coordinates in metres,
and PromptStereo depth converted from millimetres to metres. A four-frame
d1k1 sentinel used either only the first metric depth as an anchor or all four
framewise metric depths. No SCARED ground truth was used by either mode.

The single-anchor mode reaches 8.37631 EPE, 79.6278% Bad2, and 8.42805 mm MAE,
versus KMM at 1.03634/9.9698%/0.94437 on the same four frames. It reproduces
the anchor scale reasonably on frame 0, then its median disparity drifts from
71.62 to 58.77 pixels while the target remains near 71 pixels. Supplying all
four PromptStereo depths is worse at 15.61734 EPE and 99.9991% Bad2. A
diagnostic per-frame median scale correction reduces the single-anchor output
to 1.90065 EPE, still 83% worse than KMM. Its GT-only pixel oracle is 0.86075
EPE, but this unattainable headroom does not justify another learned gate
after repeated selector failures.

MapAnything processes the four views at 4.85--5.19 FPS on one A100, excluding
model loading. Accuracy fails before the real-time constraint is considered.
The direct multi-modal foundation graft is therefore closed without parameter
sweeps or datasets2--9 evaluation.

## 2026-08-01 - LAS2 asymmetric KMM unifies accuracy and real-time inference

Official Lite Any Stereo V2 was evaluated under a source-only selection
protocol. LAS2-H/L and input scale were screened only on datasets6/7. The
selected system runs LAS2-L once on frame 0, LAS2-S on every current frame,
and fixed-anchor KMM at 512x640 with half-scaled intrinsics. No learned module,
threshold, or dataset8/9-selected parameter is added.

On datasets6/7, the final system improves framewise LAS2-S from
1.93005/22.2063%/1.54799 mm to
**1.36225 EPE, 10.1738% Bad2, and 1.09601 mm MAE**. These are
29.42%/54.18%/29.20% gains, with all metrics improving on all eight clips.

The frozen datasets8/9 result is **1.39860 EPE, 14.4303% Bad2, and
1.27861 mm MAE**, improving framewise LAS2-S by 16.37%/33.19%/18.13% and
framewise PromptStereo by 12.23%/28.64%/15.28%. EPE and Bad2 improve on 7/8
clips and MAE on 8/8; d9k3 slightly regresses EPE and Bad2. Accuracy is about
1.4--3.1% weaker than PromptStereo-KMM, but the final in-memory single-A100
pipeline reaches 84.11 FPS with 11.89/11.95 ms p50/p95 latency and 383.85 MiB
peak allocated VRAM. The timed region includes preprocessing, LAS2-S, KMM,
and native upsampling but excludes disk I/O.

This is the first single operating point in the project that simultaneously
passes the predeclared accuracy and 25 FPS gates. It supports an asymmetric
compute-allocation claim for short, calibrated, mostly-rigid robotic endoscopy:
spend capacity once on a reliable metric anchor, then combine fast stereo only
where kinematic reprojection reveals new support. It does not establish
non-rigid, cross-system, or real-encoder-pose robustness.

Source-only component attribution confirms that the asymmetric anchor matters.
Using LAS2-S for both the frame-0 anchor and current frames regresses the final
d6/d7 EPE/Bad2/MAE by 5.54%/9.96%/7.64%. Retaining the LAS2-L anchor but
holding its frame-0 prediction as the fallback regresses only
1.01%/0.16%/0.78%. Thus the strongest empirical mechanism is sparse
high-capacity metric anchoring with kinematic memory. LAS2-S is useful mainly
for the remaining newly visible pixels and should not be presented as an
equally important accuracy contribution.

A seed-0, 150-step datasets1--3 adaptation of only LAS2-L `cost_agg` and
`refine_1/2/3` does not transfer. On the eight datasets6/7 frame-0 anchors,
the official model gives 1.10975 EPE, 9.5999% Bad2, and 1.07987 mm MAE.
Smooth-L1 fine-tuning regresses to 1.36099/14.7793%/1.55511, and a
`tau=10` truncated loss reaches 1.34341/15.0928%/1.49651. Both lose EPE on
all eight clips. This rules out short supervised head adaptation as the next
high-return route; neither checkpoint is propagated through KMM or evaluated
on datasets8/9.

## 2026-08-01 - BridgeDepth-RVC anchor gate is closed early

Strict review proposed one final direct stereo graft: use only the official
BridgeDepth `rvc_pretrain` prediction at frame 0, then propagate it with the
unchanged full-update KMM. The frozen input protocol preserved aspect ratio,
resized the longest side to 768, padded the bottom/right to multiples of 32,
cropped the padding after inference, and restored native disparity scale. No
fusion, scale fit, confidence gate, fine-tuning, or checkpoint selection was
allowed.

The predeclared gate required the BridgeDepth frame-0 anchor to beat
PromptStereo on at least 8/11 datasets1--3 clips. The first four parallel
results are all losses: d1k1 1.06512 versus 1.02071 EPE, d2k1 0.53540 versus
0.50096, d2k4 1.63632 versus 1.56896, and d3k3 0.97232 versus 0.94378.
Their four-clip macro regression is 4.33% EPE, 11.33% Bad2, and 3.56% metric
MAE. After four losses, even seven wins on all remaining clips could produce
only 7/11 wins, so the gate became mathematically impossible. The remaining
jobs were stopped immediately; BridgeDepth-KMM and datasets6--9 were not run.

## 2026-08-01 - FlexEndo static adaptation is useful but device-specific

FlexEndoStereo contains 284 sparse static stereo pairs across four colon and
four stomach acquisition groups. It is not video and is not used as temporal
or KMM evidence. Full-label auditing found native disparities up to about
511 px; aspect-preserving H448 inference is a better frozen LAS2-L operating
point than H512, improving equal-group EPE by 5.33% and depth MAE by 25.86%,
with a 0.60% relative Bad2 regression.

A four-fold group-held-out pilot freezes the LAS2-H feature extractor and cost
aggregation and trains only its 1.24M-parameter recurrent tail. Each fold holds
out `colon_X + stomach_X`, trains for 200 seed-0 steps on the other six groups,
and uses aspect-preserving 384x481 inputs padded to 384x512. Equal over all
eight held-out groups, EPE improves from 5.51836 to 5.09398 (7.69%, 8/8
groups), depth MAE from 0.64736 to 0.43726 mm (32.45%, 8/8), and Bad2 from
53.9496% to 52.2470% (3.16%, 6/8). Bad1 improves 2.05% on 7/8 groups.

This is a device-internal static adaptation result, not a sealed final test:
all eight groups had prior zero-shot exposure, and independence of physical
specimens/reconstruction meshes still requires metadata confirmation.
Cross-device transfer to all 20 frames of SCARED datasets6/7 is negative:
three folds regress all macro metrics; the best fold improves EPE only 0.16%
while regressing Bad2 0.26% and metric MAE 0.62%. It must not replace the
frozen SCARED video backbone.

A separate SCARED datasets1--3 recurrent-tail pilot used masked bilinear GT
resizing and froze the same LAS2-H base. It also fails the datasets6/7 anchor
gate, regressing EPE/Bad2/MAE by 7.03%/20.60%/9.57% and winning only 1/8
clips. The earlier unmasked run is invalid because bilinear interpolation
mixed zero-valued invalid GT into supervised targets. Both supervised
cross-device branches are closed. Machine-readable evidence is in
`results/flexendo_h_cv/aggregate.json` and
`results/scared_h_tail/d123_masked_anchor_gate.json`.

The result-to-claim gate is `partial` with high confidence. It confirms the
SCARED-specific real-time system, static SERV-CT transfer, and device-internal
Flex adaptation, but rejects a transferable endoscopic-video claim. The
decisive missing evidence is a newly acquired sealed calibrated robotic-video
cohort with real pose inputs and pose-independent metric GT. Further tuning on
the exposed local cohorts is not a substitute for that evidence.

## 2026-08-02 — Sparse posterior gate rejects pre-decoder modes, supports reversible commitment

Datasets8/9 were not accessed. A same-run Gate 0 on all eight dataset6/7 clips
used the released PPMStereo checkpoint and raw framewise stride-4 features.
PPMStereo reaches 1.85444 EPE and 20.9633% Bad2 under the matched evaluator.
Four distinct correlation-only modes have an oracle of 3.56547 EPE and 42.6825%
Bad2, so they cannot replace or initialize the strong video prediction. The
wrong-top1/correct-alternative population is only 2.45%, below the preregistered
10% gate. Pre-decoder sparse evidence accumulation is rejected before training.

A separately labeled post-hoc complementarity diagnostic retains the completed
PPMStereo MAP as one atom and adds three raw framewise counterfactual modes. Its
unattainable oracle changes EPE from 1.79680 to 1.34376 (-25.2%) and Bad2 from
20.2395% to 15.6230% (-22.8% relative); K=8 reaches 1.21479 EPE. This is not a
selectable result and cannot be reported as model accuracy. It supports a new,
narrower mechanism question: can an explicit temporal inference layer reopen a
strong backbone's erroneous commitment and select only the useful alternatives
without GT? The next direction is anchored counterfactual geometry, not
correlation-only initialization, output averaging, or another confidence gate.

## 2026-08-03 — Pure-RGB adaptation and frozen disparity-range routing

The inference contract is rectified stereo RGB video only. Calibration,
recorded pose, robot state, external flow, external depth, and test metadata do
not enter the model. PPMStereo was adapted with seed 0 on SCARED datasets1--5;
all model and routing choices were made on datasets6--7 and frozen before one
evaluation on datasets8--9.

The best single adapted checkpoint reaches 1.79541 EPE and 20.1941% Bad2 on
datasets6--7. A weight interpolation of two source-trained checkpoints improves
this to 1.78013 EPE and 20.0032% Bad2. The frozen RGB-only route applies the
existing source-trained PPM/Prompt gate when the released PPMStereo prediction
has mean per-frame p95 disparity at most 100 px, and otherwise uses the
interpolated checkpoint. Against released PPMStereo, datasets6--7 improve from
1.85659 to 1.75067 EPE (5.71%) and from 20.9593% to 19.1656% Bad2 (8.56%).

On the sealed datasets8--9 evaluation, the same frozen route improves EPE from
1.63034 to 1.59138 (2.39%), Bad2 from 21.3411% to 19.9965% (6.30%), metric
depth MAE from 1.56776 to 1.49464 mm (4.66%), RMSE by 3.81%, and AbsRel by
3.30%. DTCE regresses from 0.79249 to 0.80577 mm (1.68%). The route wins EPE
on 5/8 clips and Bad2 on 7/8 clips. These are meaningful accuracy gains under a
pure-RGB protocol, but the sealed EPE gain is below the requested 5% target and
temporal consistency is not improved.

The result-to-claim review is `partial` with high confidence. The supported
claim is a frozen source-trained pure-stereo-RGB adaptation/routing method that
improves the released PPMStereo baseline on SCARED without external geometry.
The evidence does not yet support doctoral-level algorithmic novelty, a
real-time full system, or improved temporal stability. The next gates are
multi-seed or paired-bootstrap confidence, end-to-end latency and memory,
DTCE non-inferiority, stronger image/video baselines, and a second endoscopic
video dataset.

## 2026-08-03 - Near-field PPS transfer does not generalize to datasets8--9

The ECCV 2024 PPSNet near-field lighting formulation was transferred to
PPMStereo in two ways, with pure stereo RGB as the only inference input. A
source-only datasets1--5 fine-tuning pilot added supervised per-pixel shading
geometry and RGB/shading correlation losses. On datasets6--7, the best loss
setting changes EPE from 1.848827 to 1.848243 and Bad2 from 20.8776% to
20.8588%; this is positive but negligible.

The released C3VD PPSNet student and teacher checkpoints were then used as
pretrained relative-disparity priors. Each prior was aligned to the SAV metric
prediction using only per-frame median and 10--90% interquantile statistics,
then injected as a clipped residual. On datasets6--7, the selected teacher
configuration (`alpha=0.1`, `max_delta=2 px`) improves the Robust-BiDA anchor
from 1.779275/19.9316%/1.427018 mm EPE/Bad2/MAE to
1.764531/19.5293%/1.415804 mm.

That configuration was frozen before one datasets8--9 evaluation over the
eight keyframes d8k0--d8k3 and d9k0--d9k3. It regresses the Robust-BiDA anchor
from 1.596183/20.2009%/1.499904 mm to
1.607488/20.9879%/1.507672 mm. The released monocular near-field teacher is
therefore not part of the final method. The experiment supports a narrower
design requirement: a useful near-field branch must be trained jointly with a
metric stereo anchor and must learn when photometric cues are invalid; direct
loss regularization and unconditional monocular-prior fusion are rejected.

## 2026-08-03 - Near-field epipolar evidence fails the representation gate

The PPSNet transfer was reformulated after strict review so that its finished
depth could no longer act as a second output expert. Near-Field Epipolar
Evidence (NFEE) instead compares frozen PPS surface representations along every
stereo disparity hypothesis and injects only a candidate log-likelihood into
PPMStereo. Datasets8/9 were not accessed.

The bounded PPS output has large unavailable oracle complementarity on all
eight datasets6/7 clips: a per-pixel oracle improves a Robust-BiDA anchor from
1.43641 to 1.13261 EPE (-21.15%) and from 15.8017% to 9.0973% Bad2 (-42.43%).
However, fixed fusion realizes less than 2% of that gain. More importantly, all
four frozen PPS near-field feature layers are weaker correspondence descriptors
than dimension-matched RGB-DINO features on both datasets.

A matched 24,576-parameter linear epipolar calibration confirms the failure.
After 2,000 seed-0 steps on datasets1--5, RGB-DINO reaches 38.75%/43.74%
candidate top-1 on datasets6/7, while PPS near-field features reach only
33.10%/30.34%. The same ordering holds with datasets1--3 training. A PPS
surface-gradient descriptor is also inconsistent across the two datasets.

Direct illumination-invariant PPMStereo correlation is negative: the matched
five-frame baseline is 1.31700 EPE and 12.84270% Bad2, while the best invariant
variant is 1.33874/13.44323%. Injecting the calibrated RGB-DINO correlation is
positive but too small: beta=0.2 reaches 1.31250/12.77674%, gains of only
0.34%/0.51%, and larger coefficients regress. No variant passes the 5% gate,
so full training and datasets8/9 evaluation are cancelled.

These experiments reject PPS output fusion, frozen PPS candidate likelihood,
and hand-crafted radiance invariance as the main mechanism. The near-field
paper title is not currently supportable. The surviving direction is explicit
large-disparity re-decision using RGB foundation features inside the native
video-stereo posterior; any future lighting claim must additionally beat an
RGB-matched and attenuation-ablated control.

## 2026-08-05 MacroStereo Result-to-Claim Gate

- Verdict: `partial`, confidence `high`.
- Supported: on SCARED datasets8--9, the complete RGB-only Accuracy chain
  improves SAV by 8.01% EPE, 17.49% Bad2, 10.26% depth MAE, and 2.59% DTCE;
  EPE improves on 6/8 clips and DTCE on 8/8.
- Isolated evidence: ESC reduces EPE from 1.5437 to 1.4857 with the other
  final-system components frozen; aggregate DTCE is unchanged.
- Unsupported: an isolated CGM or BiDA8 gain, cross-camera generalization,
  long-video robustness, clinical metric accuracy, and real-time Accuracy.
- Paper action: narrowed six overclaims, disclosed post-hoc qualitative ROI
  selection, and retained only the SCARED-specific complete-system claim.
- Next decisive experiment: frozen PromptStereo and PromptStereo+CGM rows on
  the locked protocol, followed by an unchanged-pipeline external video test.

## 2026-08-06 — MacroStereo final top-conference review loop

Three same-reviewer rounds improved the paper from 4/10 NOT READY to 6/10
ALMOST.  Frozen skip-stage controls show that ESC alone regresses PromptStereo
(1.5937 to 1.6010 EPE), whereas CGM+ESC reaches 1.4838 EPE; adding BiDA8 gives
1.4857 EPE and improves DTCE from 0.7596 to 0.7546 mm, with a paired clip
interval of [0.0029, 0.0073] mm.  All ten main-table systems have 100% valid
coverage on the common 102,203,034-pixel GT mask.  Remaining top-venue risk is
the single-rig scope, missing simple-transport/cross-backbone controls, and
spatial PromptStereo intervals that include zero, not leakage or evaluator
inconsistency.

The final result-to-claim gate returns `claim_supported: yes` with high
confidence for the narrow locked-protocol claim: lowest aggregate spatial
errors among ten evaluated systems and lower Eulerian DTCE than PromptStereo on
all eight clips using only pre-rectified stereo RGB.  It explicitly excludes
cross-rig, clinical, real-time, causal, and statistically resolved
PromptStereo-spatial claims.
