# Round 0 — Initial Research Proposal

## Working title

**Do Not Collapse the Match: Ambiguity-Preserving Correspondence Transport for Endoscopic Stereo Video**

Method name: **APCT** (Ambiguity-Preserving Correspondence Transport).

## Immutable problem anchor

The task is accurate and temporally consistent stereo endoscopic video depth
estimation. SCARED datasets 1--7 are the only training/development source;
datasets 8--9 follow the EndoDAV test split. DRENDS is the secondary benchmark.
The method must improve on released Stereo Any Video (SAV) and on an
equal-supervision fine-tuned SAV control. It must contribute a mechanism beyond
ordinary fine-tuning, ensembling, or output smoothing.

The present adaptation result is retained as a fallback, not presented as the
main scientific contribution. On the existing SCARED diagnostic split, the
best fallback (five short adapted checkpoints, prediction ensemble, and local
frame-reference projection) reaches EPE 1.5340 versus 1.6164 for released SAV.
The corresponding checkpoint-weight soup reaches EPE 1.5383. Longer
continuation training improves the held-out d1--7 validation set but transfers
worse to d8--9, demonstrating that additional supervised optimization is not
itself a sufficient research answer.

## Problem diagnosis

SAV forms all-pairs stereo correlation evidence and recurrently updates one
disparity trajectory. This is effective on natural videos and already transfers
well to endoscopy, but it eventually compresses ambiguous local correlation
evidence into one state and one disparity estimate per pixel.

That compression is especially fragile in endoscopy:

1. Co-located illumination, view-dependent specularity, vignetting, saturation,
   tissue deformation, and weak texture violate the brightness-constancy
   assumptions that make a single stereo match sharply identifiable.
2. Our probe at ground-truth SCARED correspondences measured a median left/right
   relative brightness discrepancy of 12.5%, a 90th percentile of 58%, and 97.3%
   spatially varying discrepancy, so global gain correction cannot remove it.
3. Both learned SAV and classical SGBM errors rise where this discrepancy is
   large. This identifies a shared correspondence corruption, not a monocular
   inverse-square brightness-to-depth cue.
4. Video contains repeated, differently illuminated observations of the same
   local geometry. These observations can disambiguate a correspondence only if
   the alternatives survive long enough to be compared. A single prematurely
   selected disparity cannot recover a discarded mode.

The core failure is therefore **premature posterior collapse under
radiometrically corrupted, locally multimodal stereo evidence**.

## Scientific hypothesis

Transporting a small set of disparity hypotheses and their accumulated evidence
along motion-aligned pixel tracks, while postponing collapse to one disparity,
will resolve endoscopic correspondence ambiguity better than:

- equal-supervision backbone fine-tuning;
- a per-frame multimodal posterior with immediate collapse;
- temporal smoothing of a single disparity;
- multi-checkpoint or multi-model ensembling.

The mechanism should help most in high left/right discrepancy, low-texture,
specular, and temporarily occluded regions, while preserving performance in
ordinary regions.

## Proposed method

### 1. Candidate extraction from one frozen SAV pass

For each pixel and time step, APCT reads SAV's native correlation evidence near
the recurrent disparity estimate. It performs differentiable local
non-maximum suppression and retains the top `K` distinct disparity modes
`{d_t^k, e_t^k}_{k=1}^K`, where `e_t^k` includes:

- correlation peak value and local peak margin;
- peak width/curvature;
- left/right feature-metric residual at that candidate;
- SAV recurrent context;
- an occlusion/out-of-bounds indicator.

The same frozen SAV backbone produces all candidates in one inference pass.
There is no DEFOM branch, checkpoint ensemble, or independent monocular model
in the main method.

### 2. Motion-aligned candidate-history transport

Let `W_{t-1->t}` be SAV's existing motion alignment or the lightest compatible
feature-space alignment already available in the repository. For each current
candidate `k` and transported previous candidate `j`, define a transition score

`T_t(j,k) = -rho(d_t^k - W(d_{t-1}^j))/tau_d
            + s_theta(e_{t-1}^j, e_t^k, delta_d, delta_x)`.

`rho` is a robust fixed geometric penalty. `s_theta` is the only learned new
component: a very small shared history scorer (two 1x1 layers or a two-layer
MLP). It cannot generate disparity; it only scores whether two already proposed
correspondence hypotheses form a plausible history.

In log space, APCT updates path evidence by a sum-product recursion:

`alpha_t^k = ell_t^k + logsumexp_j(alpha_{t-1}^j + T_t(j,k))`,

where `ell_t^k` is the current candidate likelihood derived from correlation
evidence. Unlike an argmax tracker, this retains several plausible histories.
The posterior is normalized over `K` candidates. Final disparity is the
posterior mean during training and either mean or MAP at evaluation.

### 3. Bounded blockwise memory

Long tracks amplify alignment errors and create unbounded history. APCT divides
time into short blocks (initially four frames). Within a block it transports
the full `K`-state posterior. Across block boundaries it passes only:

- the `K` candidate disparities;
- normalized log posterior mass;
- one compact accumulated reliability state per candidate.

Thus long-time inference is represented by a bounded sufficient-state
approximation instead of an ever-growing path tree. The primary deployment is
causal. An offline forward-backward version is an optional analysis, not a
required component.

### 4. Training

The initial mechanism experiment freezes SAV entirely and trains only
`s_theta` on SCARED d1--7 clips. This cleanly separates mechanism gain from
backbone adaptation. Losses are:

1. proper mixture likelihood of ground-truth disparity under the candidate
   posterior;
2. robust error of the posterior-mean disparity;
3. track-consistency loss evaluated only under valid motion/visibility masks;
4. a weak entropy floor early in training to prevent immediate single-mode
   collapse, annealed to zero.

The fallback adapted checkpoint can later replace the released SAV backbone,
but the primary scientific comparison uses the exact same frozen backbone.
Joint fine-tuning is a final performance variant, not evidence for the
mechanism.

## Why this is endoscopy-specific rather than arbitrary temporal modeling

APCT does not assume that brightness predicts depth. It models a distinct
endoscopic failure: the correct geometric match can have poor cross-view
radiometric agreement, producing several credible correlation modes. The
geometry is more persistent than the view-dependent photometry, so evidence
from differently illuminated observations should resolve modes over time.

Endoscopic specificity enters in three testable places:

1. candidate likelihood includes feature-metric rather than raw-brightness
   agreement;
2. multiple modes are retained precisely where radiometric corruption makes the
   local posterior broad or multi-peaked;
3. transition scoring trusts geometric continuity only under visibility and
   motion reliability, accommodating tissue deformation and tool occlusion.

## Relationship to the mathematical inspiration

The inspiration is methodological, not a claim of mathematical equivalence.
The useful principles are:

- under strict constraints, ambiguity can be real information rather than
  noise to be forcibly interpreted;
- retain a ledger of plausible microscopic histories instead of prematurely
  selecting one;
- divide long intervals into manageable blocks and pass a compact boundary
  state;
- derive a stable macroscopic estimate from accumulated microscopic
  interactions.

APCT instantiates these principles as epipolar-constrained disparity modes,
candidate path histories, blockwise message passing, and final depth. The paper
will not claim that poetry, wave kinetics, or Hilbert's sixth problem directly
derives the algorithm.

## Claimed contribution

One dominant contribution:

> APCT is a bounded-memory correspondence inference mechanism that preserves
> and transports multiple disparity histories through endoscopic video,
> delaying posterior collapse until motion-aligned evidence can resolve
> radiometrically induced stereo ambiguity.

Two supporting claims:

1. Multi-history transport improves depth beyond equal-supervision fine-tuning,
   per-frame uncertainty estimation, temporal smoothing, and checkpoint
   ensembling, particularly in corruption-stratified hard regions.
2. Blockwise state compression retains the useful long-history effect with
   bounded memory and produces calibrated uncertainty that predicts failure.

## Minimal decisive experiment set

### Experiment A — Mechanism-versus-training separation

On the held-out d1--7 validation clips, compare:

- released SAV, frozen;
- released SAV plus ordinary output smoothing/LFRP;
- released SAV plus per-frame `K` modes collapsed immediately;
- released SAV plus APCT with `K=1`;
- released SAV plus parameter-free geometric transitions;
- released SAV plus learned APCT;
- equal-supervision fine-tuned SAV;
- fine-tuned SAV plus APCT;
- the current best checkpoint/prediction ensemble fallback.

Report EPE, Bad2, depth MAE, AbsRel, temporal consistency, runtime, parameters,
and memory. Report paired clip-level bootstrap confidence intervals.

### Experiment B — Causal and mechanistic falsification

Stratify errors by ground-truth correspondence brightness discrepancy,
correlation peak margin, texture, specularity/saturation, and visibility.
Falsification controls:

- shuffle temporal order;
- use deliberately wrong motion;
- disable motion alignment;
- replace multi-history recursion with EMA/Gaussian smoothing;
- vary `K` in {1, 2, 4, 8};
- vary block length in {1, 2, 4, 8};
- remove feature-metric evidence;
- compare posterior mean, MAP, and oracle candidate recall.

A credible mechanism must show that gains grow with genuine temporal evidence
and local ambiguity, disappear under shuffled/wrong alignment, and are not
reproduced by a parameter-matched residual head.

### Experiment C — Locked generalization

After architecture and thresholds are frozen on d1--7:

1. evaluate once on the existing SCARED d8--9 protocol;
2. evaluate on DRENDS;
3. only after all development decisions are fixed, run the reserved untouched
   subsets once.

The result is positive only if APCT improves overall accuracy without degrading
temporal consistency and shows larger gains in the predeclared hard strata.

## Success and pivot criteria

Proceed as the main thesis direction only if frozen-backbone APCT:

1. beats frozen SAV by at least 5% relative EPE on held-out d1--7;
2. beats the best single-state smoothing control by at least 3% relative EPE;
3. beats equal-supervision fine-tuning or provides a statistically supported
   complementary gain when added to it;
4. improves the highest photometric-discrepancy quartile by at least twice its
   relative improvement in the easiest quartile;
5. retains at least 95% of oracle top-K candidate recall while keeping practical
   memory and runtime.

If top-K oracle recall is low, candidate extraction—not temporal inference—is
the bottleneck and must be fixed before training a scorer. If oracle recall is
high but parameter-free and learned transport fail, the hypothesis is rejected
rather than rescued through hyperparameter sweeps.

## Anticipated reviewer attacks and direct answers

**“The improvement is inevitable because you fine-tuned on SCARED.”**  
The primary APCT experiment freezes the identical released SAV backbone.
Fine-tuning is separately parameter- and supervision-matched.

**“This is just uncertainty estimation on a cost volume.”**  
Per-frame `K`-mode collapse is an explicit control. The proposed object is a
posterior over correspondence histories transported through time, not merely a
confidence value attached to one per-frame disparity.

**“This is just temporal smoothing.”**  
Smoothing operates after alternatives have been discarded. APCT transports
distinct candidate identities and can switch the selected mode. K=1, EMA,
Gaussian, LFRP, shuffled-time, and wrong-motion controls isolate this.

**“This is an expensive ensemble in disguise.”**  
All candidates come from one SAV correlation volume and one backbone pass.
Complexity is `O(T K^2 HW)` for small K, with no second foundation model.

**“The endoscopic story was invented after seeing the result.”**  
The hard strata, thresholds, and expected interaction are declared before the
prototype. The left/right discrepancy probe predates APCT and supplies a
specific falsifiable mechanism.

**“The poetry/Hilbert narrative is decorative hype.”**  
It will remain an informal design intuition only. Claims, equations, and
evidence stand independently.

## Implementation order and stop/go gates

1. Instrument SAV correlation volumes and measure top-K candidate recall on
   held-out d1--7. **Stop** if candidates do not contain the correct mode.
2. Implement parameter-free blockwise sum-product transport. **Stop** if the
   oracle transition cannot beat single-state controls.
3. Add the one small learned transition scorer and train with the frozen
   backbone.
4. Only after the mechanism passes held validation, combine it with the
   fallback adapted checkpoint and run locked external evaluations.

This order spends compute on mechanism viability before long training and
prevents a negative idea from being hidden by backbone adaptation.
