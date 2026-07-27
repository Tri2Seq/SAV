# Persistent Task Correction: reviewer-driven ablation plan

Date: 2026-07-27

Result-to-claim status: `partial`

Frozen primary endpoints: SCARED EPE and DTCE (lower is better)
Secondary endpoints: Bad2, depth MAE, AbsRel

Let `B` be released SAV disparity, `F` the adapted SAV disparity,
`r = F - B`, `D(z) = mean_t(z)`, and `A(z) = z - D(z)`. The current method is
`PTC = D(F) + A(B) = B + D(r)`.

## Claim under test

The temporal DC projection transfers part of small-learning-rate adaptation's
spatial improvement while preserving the released model's disparity-space
video trajectory. The present evidence does not yet prove that the discarded
AC residual is erroneous drift or that the correction is task-wide.

## Tier A — must-run kill-shots

| ID | Ablation | Reviewer question | Pass condition |
|---|---|---|---|
| A1 | DC/AC 2x2: `B`, `F`, `D(F)+A(B)`, `D(B)+A(F)` | Which component actually carries the gain? | PTC is the only cross-combination on the spatial/DTCE Pareto frontier. |
| A2 | Framewise `B + beta(F-B)`, beta=.25,.5,.75 | Is PTC only a convex spatial/temporal compromise? | No validation-locked beta dominates PTC on test. |
| A3 | Residual boxcar, Gaussian, causal EMA, and DFT low-pass | Is hard DC special versus ordinary smoothing? | PTC remains on or near the Pareto frontier. |
| A4 | DC amplitude alpha=0,.25,.5,.75,1,1.25,1.5 | Is alpha=1 robust or a test-set accident? | Validation shows a broad stable region; test is evaluated once at the locked choice. |
| A5 | Full per-pixel DC versus scalar, row/column, Gaussian-smoothed, and low-order 2D-DCT DC | Is this only disparity calibration? | Spatially varying DC consistently beats scalar/low-rank calibration. |
| A6 | DC/AC GT attribution and residual spectrum | Does DC align with the needed GT correction while AC does not? | `D(r)` explains spatial error; `A(r)` is weak, negative, or frequency-localized. |
| A7 | First-K to future, first-half to second-half, and leave-one-out DC | Does self-inclusion create the result? | Most gain survives when evaluated frames do not estimate their own correction. |
| A8 | Clip length and causal rolling/EMA versions | Is the method tied to exactly 20/50 frames and future access? | Predictable convergence with length and a useful causal operating point. |
| A9 | DRENDS common gauge: base affine fixed for all methods, prefix-fit/suffix-test, cross-illumination calibration | Are aligned gains caused by method-specific oracle fitting? | Gain survives a shared or held-out calibration gauge. |
| A10 | Three additional adaptation seeds (five total) | Is the small gain seed-stable? | No directional reversal; hierarchical interval for primary spatial effect excludes zero. |
| A11 | Checkpoint interpolation/task arithmetic | Is double inference necessary? | PTC gives a better Pareto point or stability than single-model interpolation. |
| A12 | Runtime, memory, and motion-compensated consistency | Is the cost justified and DTCE valid under motion? | Cost is explicit; motion-aware temporal quality is non-inferior to base. |

## Tier B — evidence expansion

| ID | Experiment | Decision |
|---|---|---|
| B1 | Cross-clip DC swap | If it fails, rename the mechanism clip-specific rather than task-wide. |
| B2 | Train-cohort global normalized-coordinate DC | Tests a transferable single-inference correction. |
| B3 | Dataset 8/9 k0--3 video-only audit | Verify every script excludes static k4. |
| B4 | DRENDS Seq03--14, clustered by organ with illumination nested | Tests whether the result extends beyond three colon sequences. |
| B5 | Adaptation trajectory at saved steps | Rules out a lucky 500-step checkpoint. |
| B6 | LR sensitivity with at least three seeds per LR | Tests whether the projection survives adaptation-strength changes. |
| B7 | Median, trimmed mean, and Huber temporal DC | Separates DC projection from the choice of arithmetic mean. |
| B8 | Sparse FT frames for DC estimation | Tests whether most double-inference cost can be removed. |
| B9 | Motion-aligned DC | Separates image-coordinate bias from scene-persistent correction. |
| B10 | Motion/specularity/texture/disparity/illumination strata | Localizes the mechanism to interpretable endoscopic failure modes. |

## Statistical protocol

- Independent reporting unit is a SCARED keyframe clip or DRENDS sequence, not
  a frame.
- Use paired hierarchical cluster bootstrap with shared resample indices.
  SCARED resamples within dataset; when five adaptation seeds exist, seed is an
  additional uncertainty level. Report delta, 95% interval, clip win rate, and
  worst seed.
- Exact eight-clip sign flips are descriptive sensitivity checks because
  keyframes within a dataset may be dependent.
- Apply Holm correction across the five reported metrics. Do not describe the
  current approximately `1e-4` mm DTCE difference as practically meaningful;
  trajectory preservation is an algebraic property.
- DRENDS has only three current sequences. Report each sequence and do not
  infer broad domain generalization from a sequence bootstrap.
- Report raw, method-specific aligned, and common-gauge DRENDS metrics together.

## Stop and pivot rules

1. If reverse DC/AC, convex interpolation, or a simple low-pass dominates PTC,
   drop the claim that temporal DC projection is the special mechanism.
2. If scalar or low-rank calibration matches full per-pixel DC, describe the
   method as calibration rather than persistent task correction.
3. If prefix/future and untouched-cohort tests fail, restrict the result to
   offline transductive correction on the current clips.
4. If DRENDS common-gauge spatial gains fail, claim only raw temporal and
   method-specific affine-aligned behavior, with the calibration limitation.

## Execution order

1. Existing-cache CPU tests: paired statistics, A1--A6, A9.
2. Causality/length tests: A7--A8.
3. In parallel on four GPUs: seeds 2--4, checkpoint interpolation, saved-step
   trajectory, then motion-compensated evaluation.
4. Freeze all choices and audit dataset 8/9 k0--3; never include static k4 in
   video evaluation.
5. Only after the core claim survives, process additional DRENDS organs and
   run Tier B evidence expansion.

Estimated must-run budget: roughly 2--4 GPU-hours plus 1--4 hours of parallel
CPU post-processing. Existing negative LoRA, SceneFlow continuation, DEFOM
initialization, and learned-gate sweeps are appendix controls and will not be
expanded.

## Progress update — 2026-07-27

- Completed: A1--A4, the principal A6 scalar/row/column controls, A10, A11,
  A12, and initial A7 frequency attribution.
- Hard-DC failed the simple-low-pass uniqueness test. Gaussian-5 LFRP is the
  strongest SCARED method, with five-seed intervals excluding zero for all five
  metrics.
- Hard-DC remains the stronger DRENDS temporal projection under a shared
  calibration gauge. A fixed Gaussian cutoff fails DRENDS DTCE for 5/5 seeds.
- Still blocking an algorithmic claim: A7 observable-to-frequency causality,
  A8--A9 causal/length tests, A13 checkpoint interpolation, A15
  motion-compensated consistency, and one-shot untouched B3 evaluation.
