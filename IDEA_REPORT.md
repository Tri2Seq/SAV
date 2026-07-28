# Gate 1 — Endoscopic stereo video: measured diagnosis and candidate directions

Date: 2026-07-25. Base: StereoAnyVideo (ICCV 2025), ckpt `StereoAnyVideo_MIX.pth`,
zero-shot, half resolution (640x512), `LAS` env, 4x A100-40GB.

Everything below is measured on this machine, not quoted from papers. Reproduction
commands are in `docs/ENDO_DATA_NOTES.md`.

---

## 1. What the measurements say

### 1.1 The private set cannot carry quantitative claims

Its `disp/*.npy` labels do not describe the images they ship with (warping with them
improves photometric L1 by 0.2-10% versus 78% on SCARED; correlation with measured
disparity 0.05 versus 0.99). The renders themselves are fine — SGBM recovers real
disparity from them (+34-62%). Seven recovery transforms were tried and all scored
worse than not warping at all. Full evidence in `docs/ENDO_DATA_NOTES.md`.
**Agreed with the user: qualitative use only in stage 1.**

### 1.2 SCARED's video ground truth decays with distance from the keyframe

The GT for video frames is the keyframe's structured-light scan warped by
kinematics. Measured over the full test set (291 clips, 5,820 frames):

| clip index within keyframe | EPE | bad-2px | valid GT | depth MAE |
|---|---|---|---|---|
| 0-1 | 0.829 | 5.7% | 44.6% | 1.57 mm |
| 2-4 | 1.088 | 11.4% | 33.1% | 2.04 mm |
| 5-9 | 1.405 | 20.7% | 25.1% | 2.63 mm |
| 10-19 | 1.187 | 16.2% | 23.7% | 3.28 mm |
| 20+ | 2.581 | 43.1% | 20.0% | 5.11 mm |

Error triples and GT coverage halves. **A number computed over full SCARED
sequences is substantially a measurement of GT decay.** This also explains why
published SCARED numbers are irreconcilable: StereoMamba evaluates all 5,909 frames
(EPE 2.64, MAE 2.55 mm), TiS-TSL uses 5-fold CV on the first 60 frames per video
(EPE 1.89). They are not measuring the same thing.

### 1.3 There is no systematic scale bias

Robust fit over 24 clips: `pred = 0.985 * gt + 0.46`, r = **0.9907**. Signed error
per disparity bin stays within [-1.7, +0.4] px. The model is not compressing or
expanding disparity — so the residual is genuine matching error, not a domain/scale
artifact that a simple recalibration would fix.

### 1.4 On trustworthy GT, the foundation model barely beats SGBM — and they fail together

Identical clips, identical pixels (GT valid AND SGBM committed), early clips only:

| GT disp bin | n | StereoAnyVideo EPE | SGBM EPE | SAV bad-2px | SGBM bad-2px |
|---|---|---|---|---|---|
| [0,16) | 0.2M | 0.497 | 0.690 | 0.33% | 1.58% |
| [16,32) | 15.3M | 0.586 | 0.646 | 2.43% | 3.11% |
| [32,48) | 17.9M | 0.682 | 0.751 | 3.19% | 4.41% |
| [48,64) | 2.3M | 1.701 | 1.824 | 17.13% | 18.11% |
| [64,80) | 0.5M | 2.663 | 3.039 | 26.96% | 30.12% |
| [80,128) | 0.2M | 0.934 | 1.043 | 6.66% | 9.85% |
| **overall** | | **0.732** | **0.806** | | |

Two things follow, and the second one killed my initial hypothesis:

1. A 2025 video foundation model is only **9% better than 20-year-old SGBM** on
   this data. SCARED as usually evaluated is close to its own noise floor.
2. I expected large disparity (endoscopic close-range) to be a *model* failure.
   It is not. Both methods degrade by the same factor at [48,80) — the ratio stays
   ~1.1x throughout. When a classical matcher and a foundation model fail in the
   same places by the same amount, the limit is in the data, not the model.

### 1.5 Region breakdown does not support a texture-based story either

Full test set: textureless EPE 1.748 / well-textured 1.620 / specular 1.516. The
spread is small, and specular regions are only 12M of 460M pixels on SCARED (ex-vivo
porcine, clean and evenly lit). The dramatic specular and textureless failures that
motivate much endoscopy literature are **not visible on this benchmark**.

### 1.6 Where headroom demonstrably remains

- **Temporal consistency.** TCC 0.526, temporal EPE 0.392. Unlike accuracy, the
  label-free temporal metrics (OPW / RTC, StereoAnyVideo's own) do not depend on GT
  quality at all, so they stay measurable exactly where SCARED's GT falls apart.
- **Better-GT datasets.** SERV-CT has CT-derived dense disparity *plus explicit
  occlusion masks* (720x576, 2 ex-vivo experiments) — far more trustworthy than
  SCARED's warped GT. C3VD has phantom-exact GT. Neither is saturated.
- **In-vivo domain.** StereoMIS is real in-vivo stereo video (with poses, no dense
  depth) containing the smoke/blood/deformation cases SCARED lacks.

---

## 2. Implication for the paper

The original plan — "improve StereoAnyVideo on SCARED" — is not supportable as the
headline claim. On reliable GT the model is at 0.73 px against a 0.81 px classical
baseline, and most of the apparent error budget on full sequences is GT decay. A
"significant improvement" measured there would largely be fitting label noise, and
a reviewer running the keyframe-distance check in §1.2 would find it.

That does not mean there is no paper. It means the contribution has to be aimed at
an axis that is still measurable. Three candidates, ranked.

---

## 3. Candidate directions

### A. Confidence-gated geometric memory for endoscopic stereo video  *(recommended)*

**Grounded in:** §1.4 (both matchers fail in the same regions => those regions are
intrinsically ambiguous per-frame) and §1.6 (temporal axis is unsaturated and
label-free measurable).

**Hypothesis.** A tissue point that is ambiguous *now* was often unambiguous
*earlier*: as the scope advances, the same surface is seen at many disparities and
many illumination angles. Per-frame stereo throws that away. StereoAnyVideo
aggregates temporally only implicitly, inside a 3D GRU over a 20-frame window, with
no notion of which pixels deserve to be remembered.

**Mechanism.** Estimate per-pixel reliability from left-right consistency plus
temporal photometric agreement; lift reliable disparities to metric depth using the
known calibrated baseline; carry them forward through scope motion; and inject them
into the cost volume as a prior at the coarse refinement levels where large
disparities are decided. Explicitly *gated* — low-confidence history is not
propagated, which is what separates this from generic temporal smoothing.

**Falsification.** If confidence-gated propagation does not beat (a) no propagation
and (b) ungated propagation on OPW/RTC/TCC at equal EPE, the idea is dead. Also
required: it must not degrade EPE on SERV-CT.

**Risk.** PPMStereo (Oct 2025) does memory construction for dynamic stereo — needs
a careful novelty check before committing. The endoscopy-specific parts (calibrated
metric baseline, co-located illumination as a confidence signal) are the defensible
delta.

### B. Illumination-physics prior for textureless tissue — **FALSIFIED, do not build**

**Hypothesis.** In endoscopy the light source is co-located with and moves with the
camera, so brightness carries a real depth cue (∝1/Z²) precisely where texture — and
therefore correlation — is weakest. Taking logs, `log I = log ρ + log(n·v) − 2 log Z`,
so in a locally uniform-albedo patch `∇log I ≈ −2 ∇log Z`. Elegant, because the very
assumption that kills correlation (no texture ⇒ no albedo variation) is what makes
the shading cue valid. LightNeuS uses this for NeRF; nothing folds it into a stereo
cost volume.

**This was tested before building anything, and it does not hold.**

*Probe 1 — SCARED, global fit* (54 frames, 20 keyframes, GT depth, estimated normals):

| test | slope (want ≈ −2) | Pearson r |
|---|---|---|
| log I vs log Z | −0.29 ± 1.49 | −0.116 |
| corrected for (n·v) | −0.36 ± 1.92 | −0.042 |
| + flat-albedo pixels only | **+0.35 ± 1.99** | −0.007 |

Restricting to flat albedo should have *improved* the fit. It made it worse and
flipped the sign. Per-frame slope std of ~1.5–2.0 is itself a signature of automatic
gain control.

*Probe 2 — SCARED, differential form with a shuffled control* (gamma-linearised,
stratified by local texture). The control pairs each patch's intensity gradient with
a **random** patch's depth gradient, so it measures what pure bias looks like:

| texture quartile | slope | Pearson r |
|---|---|---|
| Q1 (flattest) | −0.079 | −0.0132 |
| Q2 | −0.025 | −0.0021 |
| Q3 | −0.038 | −0.0020 |
| Q4 (most textured) | −0.306 | −0.0096 |
| **SHUFFLED CONTROL** | **−0.089** | **−0.0045** |

The flattest quartile — the regime the mechanism depends on — is
**indistinguishable from randomly paired data**.

*Probe 3 — C3VD, the most favourable possible test* (phantom colon, genuinely
tip-mounted light, ships GT depth *and* GT normals so nothing is estimated;
40 frames, 7.7M pixels):

| test | slope | Pearson r |
|---|---|---|
| global, (n·v)-corrected | −0.000 | −0.0001 |
| local gradient | +0.247 | +0.0116 |
| shuffled control | +0.011 | +0.0005 |

Zero globally, and the local term has the **wrong sign** (physics demands negative).

> An earlier version of probe 3 appeared to confirm the cue (global r = −0.43,
> slope −1.06). That was an artifact: C3VD normals are uint16-encoded and I decoded
> them as 8-bit. With the correct decode the signal disappears. Recorded here because
> it is exactly the false positive this direction would have been built on.

**Why it fails.** Endoscopic video is heavily processed (auto-exposure, gain, tone
curve, white balance), which destroys absolute photometric–depth relationships; wet
tissue is strongly specular and subsurface-scattering, so far from Lambertian; and
the illuminator is an extended/offset fibre bundle, not a point at the optical centre.

**Secondary argument against a *learned* version.** One could drop the physics and
learn a shading→depth module instead. But StereoAnyVideo already contains a frozen
Video-Depth-Anything encoder, which is trained precisely to extract whatever
monocular shading cues exist. A learned shading branch would largely duplicate it,
and the probes show there is little signal left to extract.

### C. Label-free test-time adaptation on the target surgical video

**Hypothesis.** Photometric + left-right consistency losses computed on the actual
surgical video close the domain gap without any labels — attractive precisely
because endoscopic dense labels are near-impossible to obtain (TiS-TSL's own
motivation).

**Why it is ranked third.** Strong practical story, but the mechanism is well-trodden
in adjacent fields and would be the hardest of the three to defend as novel at a
top CV venue.

---

## 4. Open decision (needs the user)

All three directions require re-basing the quantitative evaluation off full-sequence
SCARED. My recommendation: **SERV-CT (reliable dense GT + occlusion masks) and
SCARED early-clips as the accuracy benchmarks; label-free temporal metrics on
SCARED, StereoMIS and the private set as the consistency benchmark**, with the
keyframe-decay analysis in §1.2 published as a protocol contribution.

Blocking item for the temporal metrics: `third_party/RAFT/models/raft-things.pth`
is missing, so OPW/RTC cannot be computed yet.

## 5. Status

Done: eval harness, SCARED GT validation and decoding, private-set invalidation,
zero-shot baselines, keyframe-decay analysis, bias analysis, SGBM control,
disparity-binned head-to-head.

Not yet done: SERV-CT loader, RAFT checkpoint, novelty check of A against
PPMStereo/TiS-TSL, pilot implementation.

---

# Gate 2 — Direct-method-first pivot

Date: 2026-07-26.

The Gate-1 recommendation is no longer the active method proposal. Four attempted
physics/temporal pilots did not survive their own controls:
`probe_transport_set.py`, `pilot_ltmv_ranking.py`,
`probe_temporal_transport_consensus.py`, and
`pilot_dichromatic_plane_memory.py`. They remain as negative evidence, not paper
components.

The active workflow is now:

1. run strong natural-image methods from their official code without changing the
   model;
2. identify an endoscopic failure that repeats across models, sequences, and
   datasets;
3. rule out calibration and evaluation artefacts;
4. only then construct the smallest endoscopy-specific model and training change
   that addresses that failure.

This is also the intended paper narrative: **method used → measured problem
encountered → endoscopy-specific modelling/training → improved result**.

## Benchmark roles and fairness

- StereoAnyVideo is the video-stereo baseline and must be judged on spatial and
  temporal metrics.
- DEFOM-Stereo, MonSter, and BridgeDepth are framewise spatial controls and
  component sources. They are not ranked as inferior video models for lacking a
  temporal objective.
- Video-Depth-Anything and FlashDepth are monocular-video prior controls. Their
  oracle affine fits diagnose shape and gauge stability only; they are not
  deployable metric predictions.
- Main evidence is SCARED plus DRENDS. SERV-CT's 16 static frames are relegated to
  an independent-GT sanity check, not a headline benchmark.

## Current direct-code results

On the eight trustworthy SCARED test keyframes (datasets 8–9, offsets 0–19),
one affine inverse-depth gauge per clip gives:

| monocular video prior | MAE | AbsRel | DTCE |
|---|---:|---:|---:|
| VDA-S | 4.853 mm | 0.0740 | 0.806 mm |
| FlashDepth-L | 5.447 mm | 0.0902 | 1.509 mm |

FlashDepth-L is newer and larger but is not a better replacement here. VDA-S is
better on all three macro metrics, especially temporal consistency.

On DRENDS phantom colon (50 frames for each external/medium/high illumination
condition), raw metric predictions are:

| method | macro MAE | macro AbsRel | macro DTCE |
|---|---:|---:|---:|
| StereoAnyVideo | 21.038 mm | 0.1450 | 10.189 mm |
| DEFOM-Stereo (Middlebury) | 21.673 mm | 0.1501 | 10.858 mm |
| MonSter (Mix-all) | 21.627 mm | 0.1501 | 10.934 mm |
| BridgeDepth | 22.651 mm | 0.1573 | 11.075 mm |

These numbers must not yet be interpreted as an algorithm ranking. Across the
first ten external-light frames, the three independently executed predictions
have pairwise disparity correlations of 0.969–0.982 and differ by only
1.5–2.4 px, while each predicts about 1.13–1.14 times the disparity obtained from
the provided depth and calibration. Warping the right image with the predictions
also gives a slightly lower image-gradient residual than warping with the
depth-derived disparity; scanning the latter's scale minimizes the residual near
1.125. Therefore the shared raw error contains a DRENDS depth/image calibration
component and cannot be used as a model-failure story.

The official DRENDS evaluation code reports both raw predictions and a single
depth-space affine alignment per sequence, including for metric models. With that
alignment reproduced, the macro results become:

| method | aligned MAE | aligned AbsRel | aligned DTCE |
|---|---:|---:|---:|
| StereoAnyVideo | 10.918 mm | 0.0751 | 7.559 mm |
| DEFOM-Stereo (Middlebury) | 10.777 mm | 0.0740 | 7.819 mm |
| MonSter (Mix-all) | 10.764 mm | 0.0740 | 7.782 mm |
| BridgeDepth | 10.753 mm | 0.0738 | 7.960 mm |

The residual spatial accuracy is effectively tied, but the video model has a
small temporal advantage.

The corresponding metric-stereo results on SCARED datasets 8–9, keyframes 0–3,
offsets 0–19, are:

| method | EPE | bad-2px | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|
| StereoAnyVideo | 1.616 px | 20.87% | 1.536 mm | 0.02345 | **0.774 mm** |
| DEFOM-Stereo (Middlebury, FP32) | 1.635 px | 21.08% | **1.535 mm** | 0.02360 | 0.827 mm |
| BridgeDepth | 1.644 px | 21.29% | 1.563 mm | 0.02377 | 0.830 mm |
| MonSter (Mix-all) | 1.796 px | 23.11% | 1.625 mm | 0.02505 | 0.866 mm |

DEFOM's initial mixed-precision predictions were non-finite; an FP32 rerun
restored valid predictions and is the only DEFOM result reported. The four
methods occupy a narrow spatial band. DEFOM is therefore a useful spatial
component control, while SAV retains a small temporal advantage; this is not an
overall image-versus-video ranking.

DARES, using its released SCARED-adapted Vector-LoRA weights, gives 3.035 mm MAE,
0.0464 AbsRel, and 1.023 mm DTCE after one inverse-depth affine gauge per
20-frame clip. It improves substantially over zero-shot VDA-S spatially
(4.853 mm, 0.0740) but is less temporally stable (1.023 versus 0.806 mm).
Replacing the VDA branch blindly is therefore not supported; adaptation and
temporal structure must be separated experimentally.

## Stable SCARED failure and intervention tests

At the GT correspondence, L/R brightness constancy is strongly violated:
the median brightness difference is 11.8%, the 90th percentile is 45.8%, and
97.3% of log-ratio variance remains after removing a per-frame global gain.

The association with stereo error repeats across all four direct-code methods
on 160 early SCARED frames and 98.95M shared valid pixels:

| L/R absolute log-ratio | SAV EPE | DEFOM EPE | BridgeDepth EPE | MonSter EPE |
|---|---:|---:|---:|---:|
| [0.00, 0.05) | 1.155 | 1.162 | 1.166 | 1.217 |
| [0.20, 0.35) | 1.615 | 1.630 | 1.660 | 1.759 |
| [0.60, 1.00) | 2.971 | 3.029 | 3.077 | 3.225 |
| [1.00, 10.00) | 7.266 | 7.439 | 7.445 | 7.553 |

Excluding detected specular pixels leaves the curves essentially unchanged.
This is a stable diagnostic association, not yet a causal claim: an erroneous
SCARED GT correspondence could raise both measured log-ratio and EPE.

Two inference-time interventions establish what is *not* sufficient:

- a global right-to-left gain has no measurable effect on the hardest keyframe;
- a spatial local-gain field reduces the eight-keyframe macro EPE only from
  1.616 to 1.607 px (0.57%) and slightly worsens DTCE from 0.774 to 0.775 mm;
- feature L2/ZNCC correlation normalization does not improve spatial EPE.

The local-gain sign is consistent with the diagnostic, but the effect size is
not paper-worthy. It may be retained as an augmentation or initialization, not
claimed as the mechanism.

## DARES reference and what it does (and does not) justify

DARES directly measured a useful adaptation pattern on SCARED: zero-shot Depth
Anything V2 scored 0.091 AbsRel, full fine-tuning scored 0.076, and Vector-LoRA
plus multi-scale SSIM self-supervision scored 0.052. This supports parameter-
efficient adaptation as an experiment, but not an automatic contribution.

Before adding LoRA to the present model, we must measure where the endoscopic
gradient/update demand lies and compare at equal trainable-parameter budgets.
DARES does not address stereo metric scale, stereo-video consistency, or
cross-dataset DRENDS generalization; those are the relevant open axes here.

## Gate-2 exit condition

No bespoke method is authorized by the evidence yet. Gate 2 closes only after:

1. BridgeDepth completes on all three DRENDS illumination sequences;
2. exact early-clip SCARED spatial/temporal results are obtained for the video
   baseline without the current 20-frame trimming ambiguity;
3. the common residual is localized by condition/region and shown not to be a
   DRENDS registration artefact;
4. the selected failure is present on both SCARED and DRENDS, or the
   dataset-specific limitation is stated explicitly.

Items 1–3 are now complete for the direct-code matrix on SCARED and DRENDS.
The current remaining question is intervention: ordinary supervised SCARED
fine-tuning is running first, so any later LoRA/radiometric contribution must
beat that adaptation baseline at equal data and evaluation protocol.

Training and selection follow EndoDAV's `scared_video` split exactly: 24
keyframes from datasets 1–7 for training, three held-out keyframes
(`dataset3/keyframe3`, `dataset4/keyframe3`, `dataset5/keyframe1`) for validation,
and the eight dataset 8–9 keyframes for one-shot testing. Earlier pipeline smoke
tests that merged the three validation keyframes into training or inspected a
test keyframe for hyperparameter selection are explicitly excluded from formal
results.

## Strict-split adaptation pilot

The first direct intervention trains on the 24 EndoDAV training keyframes. Its
endoscopy-specific augmentation applies a smooth multiplicative log-radiance
field to the right view. The field varies spatially and slowly over time, which
models the stereo- and time-dependent illumination changes induced by a
scope-tip light without pretending that brightness is a monocular depth cue.

Checkpoint selection used only the three EndoDAV validation keyframes. EPE was
the primary metric and DTCE the secondary metric:

| adaptation | step | EPE | bad-2px | depth MAE | DTCE |
|---|---:|---:|---:|---:|---:|
| zero-shot | 0 | 8.106 px | 61.16% | 6.201 mm | 1.097 mm |
| ordinary full-core FT | 50 | 6.837 px | 62.08% | 4.106 mm | **0.829 mm** |
| radiance-field FT | 50 | **5.201 px** | **53.17%** | **3.522 mm** | 0.871 mm |

The radiance-field model was therefore frozen at step 50 before datasets 8–9
were evaluated. On the eight one-shot test keyframes it gives:

| model | EPE | bad-2px | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|
| zero-shot SAV | 1.616 px | 20.87% | 1.536 mm | 0.02345 | 0.774 mm |
| radiance-field FT | **1.579 px** | **20.27%** | **1.532 mm** | **0.02319** | **0.772 mm** |

The test improvement is positive but modest: five keyframes improve and three
regress. This is evidence for keeping the radiometric training component, not a
paper-level result by itself.

The same frozen checkpoint was then transported to the three untrained DRENDS
illumination sequences. Raw metric MAE changes from 21.038 to 21.004 mm and
DTCE from 10.189 to 9.990 mm. Under DRENDS' official sequence-level depth
alignment, MAE changes from 10.918 to 10.763 mm, AbsRel from 0.07509 to 0.07394,
and DTCE from 7.559 to 7.453 mm. The consistent SCARED/DRENDS sign argues
against a pure SCARED calibration shortcut, while the small effect leaves
view-dependent non-multiplicative reflection as the main unresolved mechanism.

Full-core adaptation trains 9.39M parameters and shows strong checkpoint- and
sequence-dependent forgetting. A Vector-LoRA control now adapts only the VDA
spatial and temporal attention plus the depth-feature bridge and correlation
MLP (0.444M trainable parameters, 4.7% of full-core FT). On validation, its
EPE-selected `3e-4`/75-step checkpoint reaches 6.143 px EPE, 55.67% bad-2,
4.836 mm MAE, and 0.878 mm DTCE. This is parameter-efficient and close to
ordinary full-core FT, but worse than radiance-field FT. Adding the radiance
field to LoRA improves bad-2 and MAE at the corresponding step but worsens EPE,
so the two are not simply additive under the small adaptation budget.

The validation-selected LoRA checkpoint does not transfer to SCARED 8–9:

| model | EPE | bad-2px | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|
| zero-shot SAV | **1.616 px** | **20.87%** | **1.536 mm** | **0.02345** | **0.774 mm** |
| VDA Vector-LoRA | 1.634 px | 21.49% | 1.602 mm | 0.02408 | 0.779 mm |

DARES-style adaptation of the monocular branch therefore does not repair the
stereo-video transport failure. LoRA remains an efficiency control, not the
claimed novelty.

## Long-training mechanism control

The short pilots were subsequently replaced by 500-step FP32 runs with a
OneCycle schedule. Model initialization, data order, and augmentation RNG were
made identical across optional modules. This matters: before the RNG control,
apparent differences between mechanisms were dominated by different minibatch
orders rather than the proposed computation.

On the three held-out EndoDAV validation keyframes, the stronger ordinary
fine-tuning baseline reaches:

| adaptation | EPE | bad-2px | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|
| ordinary FT, 75 steps | 4.758 px | 57.26% | 3.084 mm | -- | 0.813 mm |
| ordinary FT, 500 steps | **4.184 px** | **48.00%** | **2.698 mm** | 0.04889 | 0.815 mm |

Thus the longer run improves EPE by 12.1% and is the required adaptation
baseline for later mechanisms. Under the same 500-step trajectory:

| mechanism | EPE | bad-2px | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|
| ordinary FT | 4.184 px | 48.00% | 2.698 mm | 0.04889 | 0.815 mm |
| global dichromatic correlation | 4.113 px | 48.02% | 2.692 mm | 0.04865 | 0.813 mm |
| correspondence-level transport gate | 4.270 px | 48.98% | 2.783 mm | 0.05037 | 0.816 mm |
| transport gate + radiance augmentation | 4.217 px | **46.44%** | 2.708 mm | 0.04901 | 0.819 mm |

The global branch has only a 1.7% EPE advantage and does not improve bad-2;
the correspondence-level gate is negative. Neither is retained as the paper
mechanism. Inspection explains the failure: one scalar gate rescales the whole
local correlation vector and therefore cannot change the ranking among
disparity candidates.

RRESM provides a useful structural control rather than a frame-accuracy
competitor. Its static pipeline builds a full group-wise disparity volume,
aggregates along disparity and image axes, and applies wavelet-domain boundary
refinement. Its local `research_eso` experiments also show that specular or
synthetic radiometric augmentation alone does not reliably beat real-only
training. The transferable lesson is candidate-wise evidence aggregation.
The next mechanism therefore assigns a radiometric-transport residual to every
local disparity candidate before SAV's temporal update, while preserving the
pretrained SAV output exactly at initialization.

The candidate-conditioned implementation was then evaluated with matched
500-step runs at two random data-order seeds:

| seed | ordinary FT EPE | candidate EPE | relative change |
|---:|---:|---:|---:|
| 0 | 4.184 px | 4.164 px | +0.47% |
| 1 | 3.523 px | 3.526 px | -0.06% |

The mean paired effect is approximately +0.2%, so candidate-conditioned
transport is also rejected as the core mechanism. Adding radiance augmentation
at seed 0 improves bad-2 from 48.00% to 46.58%, but worsens EPE from 4.184 to
4.193 px and DTCE from 0.815 to 0.817 mm. No datasets 8–9 test was opened for
these validation-negative variants.

## Distribution-aligned SceneFlow direction

The next intervention moves upstream from small SCARED adaptation to the video
training distribution. A local audit found that Middlebury 2014 is a
particularly accurate geometric proxy for SCARED, even though it contains
static stereo pairs. Median per-frame disparity quantiles are:

| dataset | median disparity | p90 | p99 | median d/W | p90 d/W | p99 d/W |
|---|---:|---:|---:|---:|---:|---:|
| SCARED train | 70.24 px | 92.73 | 108.18 | 0.0549 | 0.0724 | 0.0845 |
| Middlebury 2014 | 68.00 px | 96.24 | 114.81 | 0.0501 | 0.0711 | 0.0843 |
| FlyingThings3D sample | 35.24 px | 71.24 | 98.71 | 0.0367 | 0.0742 | 0.1028 |
| Monkaa sample | 14.74 px | 57.51 | 71.14 | 0.0154 | 0.0599 | 0.0741 |
| Driving sample | 64.28 px | 215.61 | 264.51 | 0.0670 | 0.2246 | 0.2755 |

Middlebury and SCARED nearly coincide across the normalized median and upper
tail. SceneFlow's components instead mix far-biased Monkaa, lower-median
FlyingThings, and an excessively heavy-tailed Driving distribution. At GT
correspondences, median/p90 absolute log-luminance discrepancy is
0.009/0.062 for the sampled FlyingThings sequence and 0.034/0.184 for
Middlebury, compared with 0.118/0.458 on SCARED. Middlebury is therefore also
closer photometrically, although it does not fully reproduce endoscopic
radiometry.

This motivates a division of roles rather than converting Middlebury into fake
video: Middlebury defines the target spatial disparity distribution; SCARED
train defines the target cross-view radiometric discrepancy; SceneFlow retains
continuous-frame supervision and exact dense disparity. The first experiment
will reweight and rescale SceneFlow clips toward the Middlebury/SCARED disparity
band while preserving their temporal order, followed by a separately controlled
temporally smooth asymmetric radiometric transform.

### Long continuation outcome and constrained-adaptation pivot

A paired 5,000-step experiment continued the released SAV checkpoint on either
the original 48,198 SceneFlow clips or 3,410 complete clips selected by the
target disparity distribution. Both used the same optimizer, schedule, and two
random seeds. On held-out SCARED d3k3/d4k3/d5k1, full-core continuation was
strongly negative:

| training distribution | seed | EPE | bad-2px | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|---:|
| original SceneFlow | 0 | 9.863 px | 61.37% | 10.377 mm | 0.17955 | 1.545 mm |
| aligned SceneFlow | 0 | 10.640 px | 62.16% | 12.375 mm | 0.21262 | 1.608 mm |
| original SceneFlow | 1 | 7.792 px | 60.19% | 6.223 mm | 0.11120 | 1.101 mm |
| aligned SceneFlow | 1 | 6.976 px | 59.32% | 5.252 mm | 0.09474 | 1.053 mm |

The opposite paired effects show that distribution alignment contains a weak
useful signal but cannot overcome noisy full-model updates. A counterfactual
task vector, `base + (aligned - original)`, improves seed 1 over the released
SAV validation baseline from 8.106 to 7.710 px EPE and from 6.201 to 5.698 mm
depth MAE, but seed 0 and the two-seed consensus are negative. It is therefore
diagnostic evidence, not a retained result.

The next experiment preserves the released checkpoint exactly and trains only
three zero-initialized rank-8 residual adapters after SAV's multi-scale
correlation embeddings. The adapter has 6,144 parameters (0.065% of the
previously updated core), and its initialization was verified to have exactly
zero output difference from SAV. The base model and VDA branch remain frozen.
This tests whether endoscopic supervision can alter matching evidence without
erasing the released model's learned video prior.

### Correlation-adapter outcome

Four 2,000-step adapter runs varied the data-order seed and a smooth
right-view log-gain augmentation. Their 500-step checkpoints were also replayed
with residual scales 0.1, 0.25, 0.5, and 1.0 while leaving the learned
parameters fixed. Every nonzero scale worsened spatial validation metrics. At
scale 0.1, for example, EPE increases from the released SAV baseline of
8.106 px to 8.228--8.397 px across the four runs. Full-scale EPE is
9.224--10.451 px. Small DTCE changes are not accompanied by spatial gains.

The failure is not recoverable by a selector between the base and adapted
predictions: a pixelwise oracle using the four 500-step adapters improves the
pixel-weighted base EPE by only 1.8--2.5%. The low-rank correlation adapter is
therefore rejected rather than extended with more learning-rate searches.

## Temporally coherent spatial-expert correction

Frozen DEFOM-Stereo with its released Middlebury checkpoint provides a
substantially different spatial estimate on the three held-out EndoDAV
keyframes. Direct framewise averaging with SAV exposes strong complementarity,
but it also imports DEFOM's framewise temporal noise. The intervention is
therefore defined in disparity space as

`d_out(t) = d_SAV(t) + 0.5 mean_t[d_DEFOM(t) - d_SAV(t)]`.

The correction is constant along the clip's time axis. It retains SAV's
predicted disparity changes while transferring the temporally persistent part
of the framewise spatial expert. The weight 0.5 is fixed rather than selected
from the validation optimum.

Held-out SCARED validation results are:

| method | EPE | bad-2px | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|
| released SAV | 8.106 px | 61.16% | 6.201 mm | 0.11257 | 1.097 mm |
| DEFOM-Stereo (Middlebury) | 6.576 px | 56.29% | 3.755 mm | 0.06832 | 1.827 mm |
| framewise 0.5 average | 4.887 px | 52.39% | 3.435 mm | 0.06094 | 1.399 mm |
| temporal-mean correction, 0.5 | **4.891 px** | 53.73% | **3.535 mm** | **0.06190** | **1.035 mm** |

The temporal projection retains almost all of the framewise fusion's spatial
gain while changing its DTCE from worse than SAV to 5.6% better than SAV.
All three validation keyframes improve in EPE. This is the first intervention
to pass the joint spatial-and-temporal validation gate.

The locked method was then evaluated once on SCARED datasets 8--9, keyframes
0--3, offsets 0--19:

| method | EPE | bad-2px | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|
| released SAV | **1.616 px** | 20.872% | 1.536 mm | 0.02345 | **0.7737 mm** |
| temporal-mean correction, 0.5 | 1.620 px | **20.868%** | **1.530 mm** | **0.02344** | 0.7738 mm |

The easy test split leaves only small headroom because SAV and DEFOM already
agree closely. The locked correction improves depth MAE and bad-2 but is not an
EPE win, so it is not yet the final model. A continuous per-pixel oracle along
the temporally coherent correction direction has 5.7% EPE headroom on this
test, compared with 68.8% on validation. The next method must learn reliability
from the disjoint datasets 1--7 training keyframes and fall back exactly to SAV
where the spatial expert adds no supported information.

Passing DEFOM disparity through SAV's existing external-flow initialization
interface does not replace the temporal projection. Raw DEFOM initialization
gives 8.099 px EPE, 5.257 mm depth MAE, and 1.165 mm DTCE on validation.
Initializing from the stronger temporal-mean correction gives 7.784 px EPE,
6.210 mm depth MAE, and 1.100 mm DTCE. In both cases SAV skips its 1/16 and 1/8
coarse stages and only runs the 1/4 refinement, which destroys most of the
strong input estimate. This interface is retained as a reproducible ablation,
not used by the proposed path.

A 3.5K-parameter reliability field was trained on all 24 disjoint EndoDAV
training keyframes from the official split. Its inputs are expert disagreement,
the disagreement's temporal variance, and left/right gradient residuals under
the two candidate correspondences. The final layer is initialized to reproduce
the fixed 0.5 method exactly. Four 3,000-step seeds give validation EPE
5.168, 4.893, 4.893, and 4.873 px. Three seeds improve depth MAE and DTCE over
the fixed method, but only one improves EPE. Averaging all four seeds gives
4.927 px EPE. A second training construction that normalizes each clip by its
fixed-fusion error is negative for all four seeds (5.509--6.219 px EPE).
Consequently the learned gate is not selected; the seed-3 result is not
reported as a claimed improvement.

The locked temporal-mean correction transfers positively to all three DRENDS
phantom illumination sequences:

| method | raw MAE | raw AbsRel | raw DTCE | aligned MAE | aligned AbsRel | aligned DTCE |
|---|---:|---:|---:|---:|---:|---:|
| released SAV | **21.038 mm** | **0.14497** | 10.189 mm | 10.918 mm | 0.07509 | 7.559 mm |
| temporal-mean correction, 0.5 | 21.356 mm | 0.14752 | **10.164 mm** | **10.804 mm** | **0.07430** | **7.543 mm** |

The aligned metrics use the official one-affine-per-sequence DRENDS protocol.
Raw spatial metrics retain the previously measured image/depth calibration
offset and are reported rather than hidden. The correction improves all three
aligned headline metrics and raw DTCE without any DRENDS parameter selection.

## Persistent task correction

The strongest performance base is ordinary small-learning-rate adaptation of
the released SAV checkpoint on the 24 official datasets 1--7 training
keyframes. Two 500-step data-order seeds are strongly positive on held-out
d3k3/d4k3/d5k1, but direct adaptation changes both persistent endoscopic bias
and frame-dependent video behavior. The adaptation residual is decomposed into
a temporal DC component and an AC component:

`r(t) = d_FT(t) - d_SAV(t) = mean_t[r(t)] + r_AC(t)`.

Persistent Task Correction (PTC) keeps SAV's original video trajectory and
adds only the full DC task component:

`d_PTC(t) = d_SAV(t) + mean_t[d_FT(t) - d_SAV(t)]`.

It introduces no amplitude hyperparameter. On held-out validation:

| method | seed | EPE | bad-2px | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|---:|
| released SAV | -- | 8.106 px | 61.16% | 6.201 mm | 0.11257 | 1.097 mm |
| direct adaptation | 0 | 4.184 px | 48.00% | 2.698 mm | 0.04889 | 0.815 mm |
| direct adaptation | 1 | 3.523 px | 44.71% | 2.274 mm | 0.04003 | 0.803 mm |
| PTC | 0 | 4.734 px | 54.18% | 3.170 mm | 0.05650 | 1.011 mm |
| PTC | 1 | **4.101 px** | **50.02%** | **2.706 mm** | **0.04721** | **0.993 mm** |

Direct adaptation is stronger on this validation split. PTC is motivated by
the independent datasets 8--9 behavior, where direct adaptation improves
spatial metrics but slightly degrades temporal consistency. The locked
8-keyframe test result is:

| method | seed | EPE | bad-2px | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|---:|
| released SAV | -- | 1.616 px | 20.87% | 1.536 mm | 0.02345 | 0.7737 mm |
| direct adaptation | 0 | **1.541 px** | **19.60%** | **1.478 mm** | **0.02241** | 0.7793 mm |
| direct adaptation | 1 | 1.547 px | 19.70% | 1.482 mm | 0.02250 | 0.7763 mm |
| PTC | 0 | 1.557 px | 19.85% | 1.489 mm | 0.02262 | **0.7734 mm** |
| PTC | 1 | 1.564 px | 20.04% | 1.494 mm | 0.02272 | 0.7736 mm |

Both PTC seeds beat released SAV on all five metrics. Relative EPE improves by
3.2--3.7%, bad-2 by 4.0--4.9%, and depth MAE by 2.8--3.1%, while DTCE is
slightly better rather than worse. The projection therefore retains part of
the observed spatial benefit while avoiding the test-time DTCE degradation of
direct adaptation. This result alone does not establish that the discarded AC
component is erroneous temporal drift.

The same fixed operation transfers to all three DRENDS illumination sequences:

| method | seed | raw MAE | raw AbsRel | raw DTCE | aligned MAE | aligned AbsRel | aligned DTCE |
|---|---:|---:|---:|---:|---:|---:|---:|
| released SAV | -- | **21.038** | **0.14497** | 10.189 | 10.918 | 0.07509 | 7.559 |
| PTC | 0 | 22.636 | 0.15619 | **9.975** | 10.885 | 0.07468 | **7.528** |
| PTC | 1 | 22.782 | 0.15746 | 9.984 | **10.811** | **0.07422** | **7.527** |

Both seeds improve all three official aligned metrics and raw DTCE. Raw spatial
metrics remain confounded by the independently established DRENDS image/depth
calibration offset and are shown explicitly.

An independent result-to-claim review rates this evidence `partial`: the
cross-seed numerical result and exact trajectory preservation are supported,
whereas statistical significance, a task-wide interpretation of the per-clip
DC field, and superiority to simpler aggregation controls remain to be tested.
The frozen working claim and required follow-up evidence are recorded in
`findings.md`.

### Reviewer-driven mechanism controls

Paired uncertainty uses a SCARED keyframe as the resampling unit and resamples
the four keyframes within each of datasets 8 and 9. It does not treat video
frames as independent. For PTC versus released SAV:

| seed | EPE delta (95% cluster-bootstrap interval) | DTCE delta (95% interval) |
|---:|---:|---:|
| 0 | -0.0590 px (-0.1103, -0.0204) | -0.00032 mm (-0.00110, 0.00021) |
| 1 | -0.0521 px (-0.1111, -0.0088) | -0.00016 mm (-0.00080, 0.00032) |

The spatial EPE direction is supported at the current clip level. The tiny
DTCE intervals cross zero, so temporal improvement is not claimed as
statistically meaningful; the exact disparity-trajectory preservation is the
stronger statement.

Three additional adaptation seeds were then run with the identical frozen
500-step recipe. PTC improves all five aggregate test metrics for all five
seeds. A hierarchical bootstrap that resamples adaptation seed and keyframe
clip gives:

| metric | five-seed PTC delta | 95% interval | improved seeds |
|---|---:|---:|---:|
| EPE | -0.0601 px | (-0.1125, -0.0168) | 5/5 |
| bad-2px | -0.974 pp | (-2.133, -0.088) | 5/5 |
| depth MAE | -0.0493 mm | (-0.0943, -0.0101) | 5/5 |
| AbsRel | -0.000853 | (-0.001537, -0.000274) | 5/5 |
| DTCE | -0.000332 mm | (-0.001158, 0.000240) | 5/5 |

The four spatial intervals exclude zero. DTCE remains a small, statistically
uncertain empirical difference despite its consistent seed-aggregate
direction. Direct adaptation improves spatial metrics for all five seeds but
worsens aggregate DTCE for four of five seeds.

The DC/AC 2-by-2 control constructs the reverse combination
`D(SAV) + A(FT) = FT - mean_t(FT-SAV)`. On datasets 8--9:

| method | seed | EPE | DTCE |
|---|---:|---:|---:|
| PTC: `D(FT)+A(SAV)` | 0 | 1.557 px | 0.7734 mm |
| reverse: `D(SAV)+A(FT)` | 0 | 1.605 px | 0.7797 mm |
| PTC: `D(FT)+A(SAV)` | 1 | 1.564 px | 0.7736 mm |
| reverse: `D(SAV)+A(FT)` | 1 | 1.604 px | 0.7766 mm |

Thus the adapted DC carries substantially more spatial benefit, while the
adapted AC reproduces the temporal degradation of direct adaptation. A
framewise output interpolation sweep at weights 0.25, 0.5, and 0.75 produces
the expected spatial/temporal trade-off and does not consistently dominate PTC
across both seeds. For example, weight 0.75 gives EPE 1.554/1.558 px but DTCE
0.7753/0.7733 mm for seeds 0/1.

Simple spatial calibration is also insufficient. On held validation, applying
the adapted DC as one scalar gives EPE 6.183/6.081 px for seeds 0/1, and a
per-column correction gives 5.067/4.724 px. The full spatially varying DC gives
4.734/4.101 px. The gain therefore depends on a spatial correction field, not
only a global disparity offset.

Finally, the DRENDS affine gauge was fixed to the scale and shift fitted by
released SAV and reused unchanged for every PTC prediction. This is stricter
than fitting a separate affine to each method:

| method | seed | common-gauge MAE | common-gauge AbsRel | common-gauge DTCE |
|---|---:|---:|---:|---:|
| released SAV | -- | 10.918 mm | 0.07509 | 7.559 mm |
| PTC | 0 | 10.615 mm | 0.07198 | 7.446 mm |
| PTC | 1 | **10.503 mm** | **0.07119** | **7.452 mm** |

Every seed-by-sequence comparison improves all three common-gauge metrics
(18 of 18 comparisons). The aligned DRENDS gain is therefore not an artifact
of giving PTC its own oracle affine fit.

The three additional adaptation seeds reproduce this result. Across five
seeds, PTC averages 10.617 mm MAE, 0.07209 AbsRel, and 7.459 mm DTCE under the
common gauge, versus 10.918/0.07509/7.559 for released SAV. Every seed improves
all three metrics. Raw DTCE also improves from 10.189 to a five-seed mean of
9.999 mm, while raw spatial scale remains worse and is not hidden.

### Pivot: low-frequency adaptation residual

The predeclared simple-low-pass kill-shot does beat hard DC. On validation, a
centered five-frame Gaussian (`sigma=1`) is the best spatial residual filter
for both seeds, so it is transferred unchanged to datasets 8--9:

`d_LFRP(t) = d_SAV(t) + Gaussian5_t[d_FT(t) - d_SAV(t)]`.

| method | seed | EPE | bad-2px | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|---:|
| released SAV | -- | 1.6164 | 20.87% | 1.5363 | 0.02345 | 0.7737 |
| direct adaptation | 0 | **1.5406** | 19.60% | 1.4776 | 0.02241 | 0.7793 |
| hard-DC PTC | 0 | 1.5574 | 19.85% | 1.4886 | 0.02262 | 0.7734 |
| Gaussian-5 LFRP | 0 | 1.5408 | **19.57%** | **1.4772** | **0.02241** | **0.7729** |
| direct adaptation | 1 | **1.5470** | 19.70% | 1.4821 | 0.02250 | 0.7763 |
| hard-DC PTC | 1 | 1.5643 | 20.04% | 1.4940 | 0.02272 | 0.7736 |
| Gaussian-5 LFRP | 1 | 1.5472 | **19.69%** | **1.4820** | **0.02250** | **0.7720** |

Gaussian-5 loses only 0.00025/0.00027 px EPE relative to direct adaptation,
while removing its DTCE degradation. It also slightly improves Bad2, depth
MAE, and AbsRel over direct adaptation for both seeds. A causal EMA-0.5 remains
positive spatially but is weaker (EPE 1.545/1.552 px, DTCE 0.7745/0.7737 mm).

The same locked Gaussian is positive for all three additional adaptation
seeds. Across all five seeds, the seed-and-keyframe hierarchical bootstrap is:

| metric | five-seed LFRP delta | 95% interval | improved seeds | improved seed x clips |
|---|---:|---:|---:|---:|
| EPE | -0.07952 px | (-0.13256, -0.03205) | 5/5 | 28/40 |
| bad-2px | -1.335 pp | (-2.473, -0.507) | 5/5 | 27/40 |
| depth MAE | -0.06348 mm | (-0.10871, -0.02355) | 5/5 | 28/40 |
| AbsRel | -0.001105 | (-0.001810, -0.000483) | 5/5 | 28/40 |
| DTCE | -0.002029 mm | (-0.003383, -0.000641) | 5/5 | 36/40 |

All five intervals exclude zero. Mean spatial performance is essentially the
same as direct adaptation, while direct adaptation's DTCE delta is +0.00337 mm
with an interval spanning zero. This is the strongest current SCARED result.

This falsifies the special status of a hard temporal DC projection. The
surviving empirical mechanism is narrower: target adaptation supplies a useful
spatially varying, slowly changing correction, while its higher-frequency
output residual does not transfer as reliably to datasets 8--9. Gaussian-5 is
a strong diagnostic baseline rather than the final algorithm. Frequency-band
GT attribution, additional seeds, causal operation, and endoscopic
illumination/motion-conditioned spectral selection are required before this
can become the paper's algorithmic contribution.

A GT-referenced temporal Fourier attribution over all 5 seeds x 8 test clips
supports this interpretation. For each clip, both the adapted residual
`FT-SAV` and required correction `GT-SAV` are decomposed at pixels valid in all
20 frames. Frequencies 0--3 cycles per clip contain 89.8% of residual energy
and account for 95.5% of the total squared-error reduction supplied by the full
adapted residual. The same-frequency cosine for dynamic bands 1--3 is
0.387/0.355/0.296. Higher bands carry only 10.2% of residual energy and 4.5% of
its spatial error reduction. This is attribution rather than proof of a
causal cutoff, but it shows that the useful correction is strongly
low-frequency concentrated.

Gaussian-5 does not transfer its temporal gain to the longer DRENDS
illumination sequences. Under the frozen released-SAV affine gauge it improves
spatial MAE to 10.706/10.585 mm and AbsRel to 0.07257/0.07173, but DTCE is
7.608/7.591 mm versus 7.559 mm for released SAV and 7.446/7.452 mm for hard-DC
PTC. Thus a fixed five-frame cutoff is not a cross-domain solution. The result
motivates, but does not yet validate, a cutoff conditioned on measurable
motion and stereo-photometric dynamics.

This boundary reproduces over the additional seeds: five-seed Gaussian-5
common-gauge averages are 10.708 mm MAE, 0.07269 AbsRel, and 7.608 mm DTCE.
Spatial metrics improve for 5/5 seeds, but DTCE worsens for 5/5.

### Causal observable gate: negative

Following the second result-to-claim review, a six-parameter causal gate was
fit only on the 24 official datasets 1--7 training clips. It mixes fast
EMA-0.5 and slow EMA-0.95 residual states using base disparity motion, left
image change, stereo photometric discrepancy at the base correspondence, its
temporal change, and residual innovation. All inference features are
GT-independent.

The observables poorly predict the per-frame oracle mixture
(training target RMSE 0.459). On held validation the gate improves hard-DC
spatial error and DTCE for all five adaptation seeds, but it is already
dominated by fixed causal EMA-0.5 on the two pre-existing seeds: EPE/DTCE are
4.691/0.933 versus 4.330/0.868 for seed 0 and 3.830/0.908 versus 3.649/0.852
for seed 1. The gate is therefore killed before datasets 8--9 or untouched
evaluation. Global clip/time observables are insufficient; any next adaptive
model must test spatially local reliability or motion-aligned residuals rather
than add gate capacity.

### Extreme-gap continuation and cross-seed consensus

A five-seed prediction ensemble was first tested as an upper-bound control.
On held validation it reaches 3.726 px EPE and does not beat the best
constituent. Weight averaging the two strongest seeds is more useful: the
single-model checkpoint soup reaches 3.475 px EPE, 2.229 mm depth MAE, and
0.8029 mm DTCE. This is a small gain, so it is used as a variance-reduced
initialization rather than presented as the method.

Four independent 2,000-step continuations were then run from that soup with a
fixed `1e-5` OneCycle schedule. Checkpoints were inspected only at the
predeclared 250, 500, 1,000, and 2,000 steps. At 2,000 steps, all four seeds
improve all aggregate held-validation metrics:

| seed | EPE | bad-2px | depth MAE | AbsRel | DTCE |
|---:|---:|---:|---:|---:|---:|
| 0 | **2.764** | 36.50% | **1.833** | **0.03154** | 0.7958 |
| 1 | 2.815 | **36.39%** | 1.862 | 0.03225 | **0.7932** |
| 2 | 2.783 | 37.19% | 1.848 | 0.03175 | 0.7966 |
| 3 | 2.838 | 39.67% | 1.839 | 0.03157 | 0.7943 |

Their single-model weight soup scores 2.764 px EPE, 37.23% bad-2,
1.826 mm MAE, 0.03138 AbsRel, and 0.7944 mm DTCE. Relative to released SAV
on the same held validation, EPE drops by 65.9% and depth MAE by 70.6%.
This establishes a substantially stronger supervised adaptation baseline.

The large in-distribution gain does not transfer proportionally. On the
previously used d8/d9 k0--3 diagnostic clips, the locked 2,000-step soup plus
Gaussian-5 reaches 1.5560 px EPE, 20.05% bad-2, 1.4791 mm MAE,
0.02248 AbsRel, and 0.7703 mm DTCE. Every metric improves over released SAV,
but EPE is weaker than the earlier short-adaptation LFRP. Averaging all 32
saved continuation checkpoints gives 1.5500 px EPE after LFRP, so simple
trajectory SWA only partly removes the distribution specialization.

The more transferable consensus is the weight mean of the five original
500-step adaptation seeds. Gaussian-5 applied to that single checkpoint gives:

| model | EPE | bad-2px | depth MAE | AbsRel | DTCE |
|---|---:|---:|---:|---:|---:|
| released SAV | 1.6164 | 20.87% | 1.5363 | 0.02345 | 0.7737 |
| five-model output ensemble + LFRP | **1.5340** | **19.47%** | **1.4702** | **0.02230** | **0.7710** |
| five-seed weight soup + LFRP | 1.5383 | 19.56% | 1.4750 | 0.02237 | 0.7717 |

Weight averaging loses only 0.0043 px relative to five-model inference. On
the three previously used DRENDS Colon illumination sequences, hard-DC PTC
from the same soup gives common-gauge MAE/AbsRel/DTCE of
10.577/0.07181/7.462, versus 10.918/0.07509/7.559 for released SAV. The
current strongest deployable diagnostic candidate is therefore cross-seed
task-vector consensus plus a sequence-scale low-frequency projection.

This is a stronger positive result, but it is not yet the final algorithm:
base and adapted inference are both required, the projection is non-causal,
and d8/d9 k0--3 participated in diagnosis. The sealed d8k4/d9k4 clips and
DRENDS Seq03--14 remain unopened.

### Local expert headroom and failed first gate

DEFOM remains complementary after adaptation despite being weaker in aggregate.
It is more accurate than the adapted primary on 24.1%/27.2% of valid d4/d5
pixels. A time-shared spatial oracle would reduce EPE from 4.67/4.80 to
3.97/3.79 px for the initial soup. With the stronger 1,000-step primary, the
corresponding oracle is 3.10/3.11 px versus 3.52/4.12 px. Thus long
fine-tuning does not eliminate the local routing opportunity.

A three-layer spatial gate was trained only on d1--7 using disparity
disagreement, temporal variance, and stereo gradient residual features. Across
four gate seeds, the best held-validation EPE is 3.510 px, which is worse than
the 3.475 px primary soup. Its mean DEFOM weight is only 5--13%. The first
gate is rejected: global or clip-pooled photometric evidence is not sufficient
to localize the oracle regions. The next algorithmic experiment must use
motion-aligned local tracks and temporally accumulated reliability rather than
increase gate capacity.

---

# Gate 4 — A system-level adaptation hypothesis

Date: 2026-07-27. Branch: `research/system-spectral-adaptation`.

## Target and non-negotiable evaluation rule

The target is a single deployable SAV-derived model for accurate endoscopic
stereo video depth, not an output smoother, diagnostic study, or test-time
two-model ensemble. EndoDAV's official SCARED split is retained: datasets 1--7
for supervision and internal development, datasets 8--9 for locked evaluation.
The already inspected d8/d9 keyframes remain diagnostic only; d8k4/d9k4 stay
sealed until an algorithm and operating point have been frozen.

## Current literature boundary

The July 2026 search covered SAV, DEFOM-Stereo, FoundationStereo,
SMoEStereo, EndoDAV/Endo3DAC/EndoStreamDepth, temporally consistent stereo,
Stereo Matching in Time, robust synthetic-to-real transfer, consistency-aware
self-training, monocular-to-surgical temporal transfer, and temporal-frequency
video restoration. It rules out the following as standalone contributions:

- adding a generic temporal memory, recurrence, Mamba, or temporal loss;
- LoRA, adaptive-rank LoRA, MoE-LoRA, or a foundation-depth side branch alone;
- ordinary teacher-student adaptation or generic radiometric augmentation;
- disparity-output low-pass filtering or a learned version of the same;
- calling view-dependent brightness a monocular depth cue.

Frequency-aware knowledge distillation also exists in image recognition,
spatiotemporal forecasting, and video generation/compression. Consequently,
neither a DCT nor frequency-weighted teacher loss is claimed as novel by
itself. The only defensible new object would be a task-correction subspace
identified for stereo-video adaptation and causally tied to the endoscopic
candidate observation model.

The unresolved intersection is narrower: endoscopic tip illumination violates
the observation model used for stereo candidate ranking, while unconstrained
supervised adaptation can overwrite the temporal prior that makes SAV strong.
Existing work addresses either robust stereo evidence or temporal/domain
adaptation, but the search did not find a method that identifies a
view-dependent radiance nuisance at the candidate level and restricts the
resulting task correction to the transferable trajectory subspace.

## Divergent mechanisms considered

| ID | Mechanism | Fast falsification | Main collision/risk |
|---|---|---|---|
| G4-I1 | Candidate-level dichromatic radiance likelihood | GT-candidate rank under natural L/R discrepancy | specular-robust stereo |
| G4-I2 | Saturation/Poisson-Gaussian censored likelihood | candidate rank in clipped/dark strata | noise-aware stereo |
| G4-I3 | Candidate-level soft z-buffer visibility competition | occlusion-boundary Bad2 | classical occlusion reasoning |
| G4-I4 | Online residual epipolar calibration | stable non-zero vertical correction | mature self-calibration |
| G4-I5 | Stereo rolling-shutter/time-offset correction | repeatable non-zero phase | may not exist in SCARED |
| G4-I6 | Causal radiometric gauge state from reliable matches | correct-candidate margin vs local gain | photometric calibration |
| G4-I7 | Reflection counterfactual training compiler | reproduce natural residual statistics and improve transfer | domain randomization |
| G4-I8 | Kinematic-label covariance supervision | early reliable-frame transfer | heteroscedastic regression |
| G4-I9 | Left/right PSF equalization | blur-asymmetry conditional gain | blur-robust stereo |
| G4-I10 | Local EPI-slope evidence | spatial gain beyond SAV aggregation | multiview/video stereo |
| G4-I11 | Frequency-selective teacher anchoring | beat matched FT spatially without DTCE loss | distillation/temporal regularization |

The first three pilots are:

1. frequency-selective teacher anchoring, because it directly compiles the
   already replicated low-frequency adaptation phenomenon into one-model
   training and can be tested against existing matched checkpoints;
2. candidate-level dichromatic likelihood, because it acts on correspondence
   rather than treating brightness as depth;
3. reflection counterfactual training, but only after its nuisance family is
   fitted to measured stereo residuals and shown to preserve geometry.

Visibility and label covariance remain independent backup chapters. Generic
temporal aggregation, Quad-PATH, output filtering, and local expert routing are
not reopened without new evidence.

## Unifying hypothesis and required causal chain

The proposed system is provisionally called **reflection-aware
trajectory-constrained adaptation**. Its single hypothesis is:

> View-dependent tip-light radiance is a nuisance to stereo correspondence.
> A candidate-level nuisance likelihood should prevent it from producing
> erroneous adaptation gradients, while frequency-selective anchoring should
> allow persistent endoscopic task correction without overwriting SAV's
> pretrained video trajectory.

This is a system only if the following chain is measured:

```
natural/controlled reflection discrepancy
    -> incorrect candidate-gradient or output-correction spectrum
    -> dichromatic likelihood removes the discrepancy-specific component
    -> trajectory anchoring preserves the remaining transferable correction
```

Without the interaction, DichroCost and trajectory anchoring must be reported
as separate results rather than packaged as one method.

## Pilot P1: frequency-selective teacher anchoring

A frozen released SAV teacher is used during training only. For the final
student disparity trajectory \(D_\theta\), teacher trajectory \(D_0\), and the
orthogonal projector \(P_K\) onto the lowest \(K\) temporal DCT modes, the
additional training objective is

\[
  \mathcal L_{\mathrm{traj}}
  = \left\|(I-P_K)(D_\theta-D_0)\right\|_1.
\]

This does not smooth the student's output. It constrains only the *change from
the pretrained video model*, allowing low-frequency task correction while
retaining the teacher's high-frequency trajectory. The teacher is absent at
inference. The first matched controls are:

- ordinary FT, using existing seed-matched 100-step checkpoints;
- full teacher distillation
  \(\|D_\theta-D_0\|_1\), which suppresses low- and high-frequency adaptation;
- the same trajectory projection under a right-view radiometric intervention.

P1 is only a positive mechanism lead if, on held d1--7 keyframes, it improves
EPE by at least 3% relative to matched ordinary FT, improves Bad2, and does not
materially degrade the easy clip. A positive result is still an adaptation
strategy, not the final contribution.

## Pilot P2: candidate-level physical evidence

P2 must change the ordering of disparity hypotheses. For each candidate, the
residual is decomposed into a shared diffuse chromatic component and a
view-dependent sparse/specular component. The initial pilot is deliberately
non-learned and runs on frozen SAV features/candidates. It passes only if,
relative to local gain and normalized-correlation controls, it improves GT
candidate top-1 by at least five percentage points or average candidate rank
by at least 10% in the predeclared high-discrepancy valid stratum, while easy
pixels degrade by less than 0.5%.

This is not the previously rejected `CandidateRadiometricTransport`: that
zero-initialized learned residual used raw/invariant correlation and descriptor
discrepancy but encoded no explicit image-formation likelihood, and changed
500-step validation EPE by only +0.47%/-0.06% across two seeds. Reusing that
module, increasing its width, or renaming it DichroCost is explicitly
disallowed. P2 survives only if a fixed physical likelihood first passes the
candidate-ranking gate without end-to-end training.

## Pilot P3: geometry-preserving reflection intervention

P3 learns or fits a nuisance family from correct SCARED correspondences:
low-frequency illuminant/color response, sparse view-dependent highlight, and
sensor clipping. It must reproduce the natural L/R residual distribution while
leaving disparity unchanged. Smooth log-gain, generic color jitter, and
shuffled/nonphysical fields are mandatory controls. P3 proceeds to training
only after this data-level validation.

## Reviewer-facing decision matrix

The decisive experiment is a fixed \(2\times2\) design:

| candidate physical likelihood | trajectory anchoring | interpretation |
|---|---|---|
| no | no | matched ordinary adaptation |
| yes | no | physical evidence alone |
| no | yes | trajectory anchoring alone |
| yes | yes | proposed system |

The joint model must beat the stronger single component by at least 1% EPE,
show the same direction in Bad2, and exhibit a larger gain under physical
reflection intervention but not under shuffled intervention. It must then beat
the deployable weight-soup+LFRP fallback on the spatial--temporal Pareto front;
otherwise the system does not replace the fallback.

## Strict interpretation policy

- A positive P1 is not called causal, streaming, or a new temporal architecture.
  SAV consumes a clip, and a DCT training projector does not change that fact.
- A positive P2 without joint interaction is a candidate-cost contribution,
  not evidence for trajectory theory.
- A result selected on repeatedly inspected d3k3/d4k3/d5k1 is development
  evidence. Final claims require a separately locked d1--7 confirmation cohort
  before d8k4/d9k4 and unused DRENDS sequences are opened.
- No degree, publication, or positive result is guaranteed. Advancement is
  conditional on the quantitative gates above.

## Gate 4 pilot outcomes

### P1 outcome: trajectory anchoring is not a stable mechanism

The matched 500-step pilots used the same released SAV initialization,
SCARED d1--7 training data, crop and schedule. Evaluation was restricted to
the predeclared development clips d3k3, d4k3, and d5k1.

| training | seed | EPE | Bad2 (%) | DTCE |
|---|---:|---:|---:|---:|
| ordinary FT | 0 | 4.1843 | 47.999 | 0.8151 |
| trajectory anchoring | 0 | 4.1128 | 47.447 | 0.8109 |
| ordinary FT | 1 | 3.5234 | 44.706 | 0.8031 |
| trajectory anchoring | 1 | 3.5482 | 46.048 | 0.8010 |
| full teacher distillation | 0 | 4.7065 | 53.115 | 0.8118 |
| trajectory anchoring + radiometry | 0 | 4.1876 | 46.639 | 0.8136 |

Seed 0 improves EPE by only 1.7%, below the predeclared 3% gate. Seed 1
reverses the EPE and Bad2 result, although DTCE improves slightly. Intermediate
checkpoints do not contain a common positive operating point across seeds.
Full teacher distillation is substantially worse, confirming that preserving
the complete pretrained output is too restrictive, but this control does not
rescue the selectivity claim. P1 is therefore rejected as a final mechanism;
its implementation remains as a reproducible negative control.

### P2 outcome: the fixed dichromatic likelihood fails candidate ranking

The non-learned probe sampled 300,000 valid GT-centred candidate sets from the
same three held development clips. It compared seven offsets and evaluated the
predeclared high L/R-discrepancy stratum. Pairwise candidate accuracy was:

| cost | high-discrepancy pairwise accuracy | high-discrepancy top-1 |
|---|---:|---:|
| raw RGB | 0.5198 | 0.0604 |
| ZNCC | 0.5196 | 0.0884 |
| local gain | 0.5105 | 0.0691 |
| local affine | 0.5070 | 0.0655 |
| dichromatic projection | 0.5058 | 0.0571 |

The dichromatic cost does not merely miss the five-point improvement gate; it
is worse than both raw RGB and ZNCC. It is rejected before end-to-end
integration. This also blocks the proposed P1--P2 system because its required
candidate-level causal link is absent.

### Gate 4 decision

Gate 4 does not proceed to P3 or the 2x2 system experiment. Hyperparameter
tuning cannot repair the missing cross-seed effect in P1 or the wrong
candidate ordering in P2. The next branch instead tests whether a stronger
multi-frame geometric foundation prior can replace SAV's VDA branch and
transfer useful structure under one deployable video model.

---

# Gate 5 — Foundation-prior replacement and witnessed transport

Date: 2026-07-27. Branch: `research/foundation-prior-replacement`.

## Direct replacement controls

Three official video/monocular models were run without architectural changes
on the held d3k3/d4k3/d5k1 development clips. All values use one oracle affine
inverse-depth gauge per 20-frame clip, so they measure prior shape and gauge
stability rather than deployable metric depth.

| prior | macro MAE (mm) | macro DTCE (mm) |
|---|---:|---:|
| VDA-S | 5.126 | 0.799 |
| DARES (released SCARED LoRA) | **3.840** | 1.035 |
| DA3-BASE, 20-frame joint | 6.801 | 0.804 |
| EndoDAV (released SCARED video checkpoint) | 5.844 | 0.902 |

DA3 joint inference is materially better than independent inference on d3k3
(MAE 11.772 to 4.648 mm, DTCE 2.381 to 1.296 mm) and improves d5k1 DTCE
(1.458 to 0.623 mm), but worsens d4k3 spatial MAE (3.163 to 5.991 mm). It
contains multi-frame coupling but is not a uniformly stronger prior. On the
eight already used d8/d9 keyframes, EndoDAV gives 5.212 mm MAE and 0.888 mm
DTCE, weaker than the previously measured VDA-S result of 4.853/0.806.
Consequently neither newer DA3 nor endoscopy-specific EndoDAV is accepted as a
blind VDA replacement.

## Stereo-witnessed shape transport

An oracle complementarity probe at SAV's candidate resolution showed genuine
headroom. SAV has 2.025 px EPE, while a clip-affine DARES shape prior gives
1.232 px; the best clipwise convex blend gives 1.033 px and a pixel selector
gives 0.791 px. The best blend is nevertheless zero on d3k3 and large on
d4k3/d5k1, so unconditional fusion is invalid.

The first self-certification signal, the fraction of pixels where SAV's centre
candidate beats all neighbouring candidates, predicts the three development
clips but fails on the reserved d6--7 confirmation clips. A learned pixel MLP
also improves development EPE only to 1.728--1.753 px across three seeds and
slightly harms the easy clip.

A stronger observation is disagreement between heterogeneous stereo witnesses.
Across 27 d1--7 keyframes, mean SAV--DEFOM disagreement has correlation 0.958
with SAV EPE. This motivates the constrained transport rule

\[
  d_{\rm out}=d_{\rm SAV}+\alpha(d_{\rm DARES}^{\rm aligned}-d_{\rm SAV}),
  \qquad
  \alpha=\operatorname{clip}\left[
    18.938\max(\delta^2-0.01^2,0),0,1\right],
\]

where \(\delta\) is mean SAV--DEFOM disagreement divided by median SAV
disparity. DARES is aligned only on the lowest-disagreement 20% of pixels to
the SAV/DEFOM consensus. The zero value and zero derivative in the 1%
consensus neighbourhood are structural safety constraints.

With the single coefficient fitted on d1--5, the rule improves d3--5 EPE from
2.025 to 1.213 px and Bad2 from 37.40% to 20.01%. It exactly preserves the
frozen d6--7 confirmation macro metrics, 0.4096 px EPE and 1.356% Bad2. This
is a strong internal mechanism result.

It does not improve the used d8/d9 keyframes: every normalized stereo
disagreement lies between 0.0030 and 0.0066, inside the frozen consensus
deadzone, so every \(\alpha\) is zero. This is correct abstention, not a
positive final result. The method therefore cannot replace the deployable
adaptation fallback.

## Spatial detail transport control

To test whether DEFOM contributes only boundary detail, its instantaneous
correction was decomposed with a fixed spatial Gaussian scale of 2 pixels and
only the high-frequency residual was transported. A closed-form d1--5 fit
gives coefficient 0.652. The intervention is negative on all three cohorts:

| cohort | SAV EPE | detail-transport EPE |
|---|---:|---:|
| d3--5 development | **2.0215** | 2.0236 |
| d6--7 confirmation | **0.4356** | 0.4395 |
| used d8/d9 keyframes | **0.3912** | 0.3918 |

Bad2 and disparity temporal consistency also worsen. Thus neither low-frequency
shape transport nor direct high-frequency output transport explains the
remaining d8/d9 gain needed.

## Gate 5 decision

Gate 5 establishes a useful system design principle—one model proposes shape,
two independent stereo witnesses determine whether transport is safe—but the
official-test operating point abstains everywhere. It remains a mechanism
control, not the claimed system.

The next branch must act during training and inference inside one SAV-derived
model. Its target is the full-resolution local residual shared by SAV and
DEFOM on d8/d9, using training-only teachers or features rather than a
test-time third network. DA3, EndoDAV, fixed prior fusion, candidate-margin
gating, and output-domain spatial filtering are closed unless new evidence
changes their causal premise.

## Gate 6 opening control: normalized phase refinement

The first single-model/local control uses no external network. Left and right
images are locally contrast-normalized, the right image and horizontal
derivative are warped by SAV disparity, and a robust 5x5 Gauss--Newton update
is computed and clipped to two pixels. Its single coefficient is fitted in
closed form on d1--5 and equals -0.309.

The update is negative across every cohort. EPE changes from 2.0215 to 2.0258
on d3--5, 0.4356 to 0.4531 on d6--7, and 0.3912 to 0.4030 on the used d8/d9
keyframes. Disparity temporal consistency also worsens in all three cohorts.
Local normalization therefore does not make direct brightness-gradient
refinement valid under endoscopic view-dependent radiance. Window, clipping,
and damping sweeps are disallowed.

The next allowed intervention is training-only feature/candidate distillation
into one SAV-derived student. External image or monocular models may act as
teachers, but no extra model, oracle gauge, output filter, or non-causal
ensemble may be required at inference.

---

# Gate 7 — Post-radiance endoscopic evidence search

Date: 2026-07-28. Branch: `research/material-radiance-commutation`.

## Search boundary

The material-radiance route passed its selected held gate but failed the
frozen d8/d9 material-identity control: shuffled commutation was better on
every aggregate endpoint. The search therefore excludes radiance
commutation, output transport, temporal target distillation, generic local
normalization, and post-hoc smoothing. The next mechanism must alter stereo
evidence itself, expose an endoscopy-specific physical or geometric premise,
and pass a frozen-feature probe before training.

Recent stereo work already covers recurrent video matching, memory-based
propagation, foundation priors, motif/channel attention, selective mixtures,
and robust Census/gradient-style matching. Merely adding temporal memory,
another monocular prior, HOG/Census, or a generic cost-volume attention block
is therefore neither isolated nor a credible novelty claim.

## Ranked candidates

| rank | candidate | endoscopic premise | disposition |
|---:|---|---|---|
| 1 | calibrated epipolar-jet correlation | smooth deforming tissue has coherent local disparity derivatives | run first; rejected by frozen-feature gate |
| 2 | metric quadratic surface-hypothesis transform | calibrated disparity curvature encodes local tissue surface shape | deferred; overlaps PatchMatch/surface fitting and needs evidence beyond the failed jet premise |
| 3 | PSF-commuted stereo evidence | the two optical channels have stable, unequal endoscopic blur | deferred; requires measured rig-specific PSFs before it is more than generic blur augmentation |
| 4 | tangent-pullback correlation | stereo evidence should be compared in a local surface tangent frame | rejected as dependent on an unverified tangent estimate |
| 5 | sequence-consensus epipolar self-calibration | small rig drift is shared over a sequence | deferred until calibration residuals are measured on raw sequences |
| 6 | visibility-censored correlation | specular/occluded evidence should not enter the same likelihood | rejected as too close to established visibility and robust-cost modeling without a new observable |
| 7 | metric-footprint adaptive correlation | a fixed pixel support covers different tissue area with depth | deferred; calibration-aware scale alone is a weak central claim |
| 8 | rig-time epipolar sheet | repeatable scope motion may induce a low-dimensional evidence manifold | rejected as underspecified and likely confounded with temporal memory |

## Frozen-feature gate

The rank-1 probe compared the original diagonal feature path, 15 fixed
integrable slope/curvature paths, and 15 center-matched shuffled paths around
GT disparity. Advancement required the fixed bank to improve top-1 and
pairwise candidate accuracy by at least five percentage points on each held
clip, while shuffled paths retained no more than 20% of the gain.

| clip | diagonal top-1 | fixed-jet top-1 | delta | diagonal pairwise | fixed-jet pairwise | delta |
|---|---:|---:|---:|---:|---:|---:|
| d3k3 | 0.39805 | 0.37474 | -0.02331 | 0.87011 | 0.84724 | -0.02287 |
| d4k3 | 0.26169 | 0.22692 | -0.03477 | 0.72394 | 0.69273 | -0.03120 |
| d5k1 | 0.21418 | 0.19580 | -0.01838 | 0.67934 | 0.65322 | -0.02612 |

The fixed bank is worse on both endpoints for every clip. Its macro top-1 is
0.26582 versus 0.29131 for the original diagonal path. Random paths are worse
again at 0.19693, but this does not rescue the candidate. The method is
stopped before module implementation, path tuning, training, or d8/d9 access.

## Decision

No post-radiance candidate currently satisfies the minimum evidence required
for end-to-end training. The quadratic-surface and PSF routes are not promoted
by default: the former needs a distinct candidate-ordering result, and the
latter needs measured cross-channel optical asymmetry. Continuing by stacking
them onto the failed jet would obscure causality and weaken a thesis defense.
The next admissible step is measurement: quantify stable calibration, PSF, or
sequence-level epipolar residuals on training-only data, then preregister one
mechanism whose physical variable is directly observed.
