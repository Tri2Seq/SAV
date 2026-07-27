# Round 0 Initial Proposal — Counterfactual Radiance-Orbit Matching

## Status

Proposal only. No result below is claimed unless explicitly marked as measured.
The method is designed to be rejected if it cannot beat ordinary long
fine-tuning under matched supervision.

## Problem Anchor

Estimate accurate and temporally stable metric depth from stereo endoscopic
video. Use SCARED datasets 1--7 for training and datasets 8--9 for testing
following the EndoDAV split, with DRENDS as the secondary transfer benchmark.
Start from the released Stereo Any Video checkpoint and preserve its natural
video prior. The required advance is a mechanism that beats both released SAV
and equal-budget long SCARED fine-tuning; it may not rely on a test-time teacher,
checkpoint ensemble, oracle gauge, or output filter.

## What Is Already Known

1. Released SAV is already strong on the used SCARED d8--9 protocol: 1.616 px
   EPE, 20.87% Bad2, 1.536 mm depth MAE, and 0.774 mm DTCE.
2. Ordinary SCARED adaptation is the strongest explanation that every new
   method must defeat. The current deployable fallback is a single
   adapted-weight soup plus local frame-reference projection, at about 1.538 px
   EPE on the used d8--9 protocol.
3. At correct SCARED correspondences, the median left/right brightness
   discrepancy is 11.8%, p90 is 45.8%, and 97.3% of the log-ratio variance
   remains after removing global gain. Across 98.95M common pixels, four direct
   stereo methods all degrade monotonically with this discrepancy: SAV EPE
   rises from 1.155 px below 0.05 absolute log-ratio to 7.266 px above 1.0.
   This is an association, not yet a causal claim.
4. A temporally smooth asymmetric right-view radiance field used during short
   SCARED training improves the used d8--9 result from 1.616 to 1.579 px and
   has the same small positive direction on DRENDS. Thus counterfactual
   radiance training has a real but insufficient lead.
5. Global/local gain correction, feature normalization, fixed dichromatic
   candidate costs, candidate transport, normalized phase refinement, a
   low-rank correlation adapter, and recursive local candidate transport have
   all failed decisive controls. The new method must not rename or enlarge
   these mechanisms.
6. Distribution-aligned SceneFlow full-core continuation is unstable across
   seeds. A released checkpoint must therefore be adapted through a tightly
   constrained parameter-efficient interface rather than relearned.

## Literature Boundary

- Stereo Any Video supplies the frozen video-stereo prior and temporal
  architecture: <https://arxiv.org/abs/2503.05549>.
- DARES shows that hierarchical LoRA can adapt an endoscopic monocular
  foundation model, but does not solve metric stereo or video consistency:
  <https://arxiv.org/abs/2408.17433>.
- CMD explicitly suppresses multimodal target-domain cost distributions:
  <https://arxiv.org/abs/2504.21302>. Our method must not claim disparity
  multimodality itself as new.
- StereoFlow, posted 2026-07-22, already models static-stereo ambiguity with a
  diffusion transformer and transition flow matching:
  <https://arxiv.org/abs/2607.19986>. A generic generative disparity posterior
  is therefore closed as the contribution.
- AquaStereo combines geometry-preserving domain generation and
  self-distillation for underwater stereo:
  <https://arxiv.org/abs/2607.04303>. Merely translating AquaStereo from water
  to endoscopy would be incremental.

The unresolved difference is precise. AquaStereo tries to make generated
left/right appearances consistent. In an endoscope, correct matches can remain
strongly inconsistent because the two views observe a wet surface under
tip-mounted illumination from different view directions. The target is
therefore not image consistency or feature equality. It is invariance of the
*relative evidence between disparity candidates* under geometry-preserving,
view-asymmetric radiance interventions.

## Two Routes Considered

### Route A — Analytic counterfactual intervention and candidate-margin invariance

Fit a low-dimensional stochastic radiance intervention family to unlabeled
SCARED d1--7 correct/high-confidence correspondences. Apply paired,
geometry-preserving but view-asymmetric interventions to SceneFlow video.
Adapt only a small SAV matching interface so that disparity-candidate logit
margins remain stable across two independently sampled radiance realizations.

Advantages: one trainable mechanism, exact SceneFlow geometry, cheap paired
counterfactuals, no generator at inference, and a direct causal intervention
test. Risk: a reviewer may call it augmentation unless margin invariance beats
the identical intervention distribution with disparity supervision alone.

### Route B — Foundation relighting plus generative disparity posterior

Use a depth-conditioned video diffusion model to render endoscopic SceneFlow,
then learn a temporal flow-matching disparity posterior.

Advantages: higher visual realism and direct multimodality. Risks: it collides
with both AquaStereo's depth-conditioned generation/self-distillation and
StereoFlow's generative disparity model, adds two large trainable systems, and
makes attribution difficult. It is also much less feasible before a decisive
pilot.

### Selection

Proceed with Route A. Route B is rejected unless Route A demonstrates that the
analytic intervention family is the limiting factor rather than the learning
objective.

## Dominant Scientific Hypothesis

Let \(G\) denote stereo-video geometry, \(d(G)\) its disparity, and
\(\nu=(\nu_L,\nu_R)\) a view- and time-dependent radiance nuisance. Endoscopic
images are observations \(x_\nu=R(G,\nu)\). For interventions that change
\(\nu\) while preserving \(G\), the correct correspondence is invariant, even
though raw pixels and learned descriptors need not be:

\[
  d(R(G,\nu)) = d(G).
\]

The proposed claim is not that radiance predicts depth. It is:

> Adaptation succeeds when it suppresses the nuisance sensitivity of
> ground-truth-relative candidate margins while leaving SAV's clean video
> trajectory prior intact.

This hypothesis predicts a mechanism-specific result. Paired
candidate-margin invariance should outperform (i) the same radiance
interventions with disparity supervision alone and (ii) generic feature
matching, especially in high natural left/right-discrepancy strata. If it does
not, the mechanism is false even if some augmented model improves average EPE.

## Method: CROM

The proposed system is **Counterfactual Radiance-Orbit Matching (CROM)**.

### 1. Geometry-preserving endoscopic intervention family

For a clean SceneFlow stereo video \(x\), sample two counterfactual nuisance
trajectories \(\nu^a,\nu^b\). Each contains:

- a slowly varying per-view log-illumination/color field;
- sparse, soft view-dependent highlight lobes;
- a monotone camera-response perturbation and sensor clipping;
- temporally correlated parameters, with left/right parameters coupled but
  not equal.

The interventions act only on RGB. SceneFlow disparity, occlusion, and temporal
order are unchanged. The nuisance parameter ranges are fixed by matching
predeclared d1--7 train statistics: absolute log-ratio quantiles, spatial
residual spectrum after global-gain removal, saturation rate, and temporal
autocorrelation. SCARED depth labels are not used to fit the intervention.

The intervention compiler is accepted before training only if it matches these
statistics substantially better than global color jitter and the existing
smooth log-gain field while preserving the exact SceneFlow disparity files.

### 2. Candidate-margin object

SAV does not expose a categorical disparity posterior, so CROM does not invent
one. On each wide horizontal AAPC iteration, the existing tensor contains four
feature groups and all \(9\times9\) pairs of left/right offsets
\(a,b\in[-4,4]\). Each pair votes for a relative disparity residual
\(\delta=b-a\in[-8,8]\). Aggregate the uncompressed dot-product evidence over
all groups and offset pairs with the same \(\delta\) using a fixed mean. Denote
the resulting 17 candidate energies by \(e_\theta(x,\delta)\).

For the current detached flow at that scale, map ground-truth disparity to the
nearest supported residual \(\delta^\star\); pixels outside the support are
masked. Define:

\[
  m_\theta(x,\delta)=
  e_\theta(x,\delta^\star)-e_\theta(x,\delta).
\]

Only relative margins are constrained. Absolute activations and descriptors
may change with illumination, avoiding the over-constraint of feature L1
distillation. The narrow \(3\times3\) AAPC iterations retain the released SAV
path but are not included in this loss. This definition uses an exact
pre-existing AAPC channel-to-residual mapping and requires no auxiliary
candidate head.

### 3. Finite-difference orbit objective

For two nuisance realizations of the same geometry, use

\[
  \mathcal L_{\mathrm{orbit}}
  = \sum_{s,i,\delta} w_\delta
    \rho\!\left(
      m_\theta(x_{\nu^a},\delta)-m_\theta(x_{\nu^b},\delta)
    \right),
\]

where \(s\) indexes scale, \(i\) refinement iteration, \(w_k\) emphasizes
competitive candidates, and \(\rho\) is smooth L1. This is a finite-difference
penalty on the nuisance-tangent derivative of the decision margin. It does not
force a unimodal posterior, does not copy a teacher output, and does not smooth
the final disparity.

Both counterfactual branches also receive the ordinary supervised SAV sequence
loss against the unchanged SceneFlow disparity. A clean branch receives the
same loss and a frozen-SAV preservation term on final disparities. The total
objective is:

\[
  \mathcal L =
  \mathcal L_{\mathrm{sup}}^{clean}
  + \mathcal L_{\mathrm{sup}}^{a}
  + \mathcal L_{\mathrm{sup}}^{b}
  + \lambda_o\mathcal L_{\mathrm{orbit}}
  + \lambda_p\mathcal L_{\mathrm{preserve}}.
\]

The clean preservation weight is fixed by a source-retention gate rather than
selected on SCARED test data.

### 4. Parameter-efficient interface

Freeze the released SAV backbone, VDA branch, correlation MLP, and recurrent
update. Insert one shared zero-initialized rank-8 residual feature adapter
before AAPC:

\[
  A(F)=F+U\,\mathrm{GELU}(VF).
\]

The same \(A\) processes left and right concatenated matching features at the
base scale; the two coarser scales are fixed average pools of those adapted
features. Thus the single adapter directly changes the AAPC candidate energies
on which the orbit loss is defined. \(U\) is zero-initialized, so the complete
model exactly reproduces released SAV before training. The exact same adapter
and parameter budget are used for every control.

The earlier post-correlation rank-8 adapter is not reused: it remapped an
already collapsed 128-channel correlation embedding, could not be supervised
through individual residual candidates, and was negative. CROM moves the
parameter-efficient interface to the smallest point where the proposed
candidate-margin mechanism is actually observable.

After a SceneFlow counterfactual stage, continue the same LoRA parameters on
SCARED d1--7 with long matched training. During SCARED training, use supervised
sequence loss plus the same paired orbit loss; do not introduce another
endoscopy-specific module.

### 5. Inference

Inference is exactly one SAV-derived video model with merged LoRA weights.
There is no renderer, clean branch, frozen teacher, second stereo network,
checkpoint soup, posterior sampling, or output-domain correction.

## Why This Is Not Ordinary Fine-Tuning

Ordinary fine-tuning learns from one observed radiance realization per labeled
geometry. CROM observes multiple counterfactual radiance realizations with
identical geometry and constrains the derivative of candidate decisions along
that intervention family. Its necessary evidence is not just lower test EPE:

1. the candidate-margin variance across held radiance interventions falls;
2. candidate ranking remains stable while raw feature distance is allowed to
   change;
3. the gain over augmentation-only grows in natural high-discrepancy pixels;
4. breaking geometry preservation or shuffling intervention pairs removes the
   extra gain.

Without all four, the paper may only claim a useful augmentation recipe.

## Novelty and Elegance Argument

CROM has one dominant trainable mechanism: nuisance-tangent regularization of
stereo candidate margins. The renderer is a training intervention compiler,
not a second prediction model. LoRA is an efficiency interface, not a claimed
contribution.

Relative to AquaStereo, CROM intentionally models correct cross-view
appearance inconsistency rather than removing it, and constrains candidate
decision margins rather than matching full features. Relative to CMD and
StereoFlow, it is agnostic to whether the disparity posterior is uni- or
multimodal; it controls which changes in that posterior may be caused by
view-dependent radiance. Relative to DARES, it adapts stereo correspondence
evidence under controlled interventions rather than only a monocular
foundation representation.

## Claim-Driven Validation Sketch

### Claim 1: CROM learns the intended invariance rather than benefiting only from augmentation

- Minimal experiment: fixed \(2\times2\) design on identical SceneFlow and
  SCARED samples: no intervention/no orbit loss; intervention only; orbit loss
  with generic jitter; fitted endoscopic intervention plus orbit loss.
- Baselines/ablations: ordinary long FT; identical LoRA with supervised
  augmentation; full-feature L1 consistency; shuffled geometry pairs;
  left/right-shared intervention.
- Metrics: held-intervention candidate-margin variance, GT candidate rank,
  SCARED EPE/Bad2, natural discrepancy-stratified EPE.
- Required evidence: fitted-intervention CROM beats augmentation-only by at
  least 3% relative EPE on internal confirmation, improves Bad2, lowers margin
  variance, and loses the incremental advantage when geometry pairing is
  shuffled.

### Claim 2: The same mechanism improves deployable endoscopic stereo video

- Minimal experiment: lock recipe, train on SCARED d1--7, evaluate once on
  d8k4/d9k4 and the unused DRENDS cohort.
- Baselines: released SAV; equal-step full-core FT; equal-parameter LoRA FT;
  current single-model fallback; SAV trained with the same intervention but no
  orbit loss.
- Metrics: EPE, Bad2, metric depth MAE/AbsRel, DTCE and motion-compensated
  temporal consistency, runtime and parameter count.
- Required evidence: beat ordinary FT and the single-model fallback spatially,
  retain or improve DTCE, preserve direction on DRENDS, and show a significant
  paired per-clip effect with bootstrap confidence intervals.

## Experiment Handoff Inputs

- Must-prove claims:
  1. candidate-margin invariance adds value beyond the same augmentation;
  2. its gain is localized to the radiance-discrepancy mechanism;
  3. it survives locked SCARED and DRENDS evaluation in one deployable model.
- Must-run ablations:
  augmentation only, feature consistency, shared-view intervention, shuffled
  geometry pairing, no SceneFlow stage, ordinary full-core FT, equal-budget
  LoRA FT.
- Critical datasets/metrics:
  SceneFlow for exact counterfactual geometry; SCARED d1--7 train and d8--9
  test per EndoDAV; DRENDS transfer; EPE, Bad2, depth MAE, DTCE, candidate rank,
  and orbit margin variance.
- Highest-risk assumptions:
  the fitted analytic nuisance family covers the relevant SCARED radiance
  tangent directions; SAV's candidate logits are accessible before destructive
  compression; the remaining gap after strong ordinary FT is still correlated
  with radiance discrepancy.

## Compute and Timeline Estimate

- Compiler/statistics pilot: 4 A100s, 2--4 GPU-hours.
- One-clip overfit and candidate-margin instrumentation: 1 A100, <2 GPU-hours.
- Four matched mechanism controls, two seeds, 5k SceneFlow steps: 4 A100s,
  approximately 40--80 GPU-hours depending on two-branch reuse.
- Long SCARED adaptation and confirmation: 4 A100s, approximately 20--40
  GPU-hours.
- Locked evaluation and ablations: 10--20 GPU-hours.
- No new annotation is required.

## Stop Rule

Stop CROM before locked test evaluation if it does not beat the
augmentation-only control on both internal EPE and Bad2, or if its candidate
margin variance falls without an improvement in GT candidate rank. Do not add
a diffusion generator, second teacher, larger adapter, or output filter to
rescue a failed causal mechanism.
