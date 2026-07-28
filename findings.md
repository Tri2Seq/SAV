# Research findings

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
