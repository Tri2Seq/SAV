# Experiment Plan — Sampled SCR-DRO

**Problem**: accurate and temporally stable endoscopic stereo video depth beyond
ordinary fine-tuning
**Method thesis**: surface-coupled view-asymmetric radiance environments plus
empirical worst-environment local candidate ordering improve a frozen SAV
matcher beyond identical hard-radiance augmentation.
**Date**: 2026-07-27

## Claim Map

| Claim | Why it matters | Minimum convincing evidence | Blocks |
|---|---|---|---|
| C1: candidate-order supervision is a mechanism, not augmentation | rules out the mean reviewer explanation | matched augmentation-only control loses by ≥3% relative EPE; candidate misorder and Bad2 improve; shuffled surface transport removes most incremental gain | B1, B2 |
| C2: the mechanism yields one deployable endoscopic video model | establishes task value beyond the pilot | locked SCARED and DRENDS improve over ordinary FT/current single-model fallback without temporal regression | B3, B4 |
| Anti-claim: gain is only feature-norm inflation or hard-sample mining | protects scientific interpretation | identical worst-clip selection; logged feature norms/singular values; same 2,048 parameters and recurrent compute | B2 |

## Paper Storyline

- Main paper must prove: valid endoscopic uncertainty family; matched
  augmentation isolation; primary SCARED result; DRENDS transfer.
- Appendix can support: parameter diagnostics, per-scale candidate accuracy,
  extra \(K\) sensitivity after the mechanism passes.
- Intentionally cut: diffusion rendering, new VDA branch, DEFOM test-time
  fusion, projected ascent, additional temporal loss, broad rank/LR sweeps.

## Experiment Blocks

### B1 — Environment Validity

- Claim tested: the training environments reproduce the measured nuisance
  without changing geometry.
- Dataset: SCARED d1--5 domain-wise orbit fit; d6--7 internal held-statistics
  check; SceneFlow geometry.
- Compared systems: global color jitter; existing image-plane log-gain field;
  shared-view surface field; full view-asymmetric surface coupling; shuffled
  transport.
- Primary metrics: error in p50/p90 absolute log-ratio, post-global residual
  spectrum, saturation/highlight area, temporal autocorrelation.
- Secondary: common support fraction and exact disparity-file identity.
- Setup: no network training; fixed RNG seeds; all thresholds frozen.
- Success: the full-coupling orbit is best on the normalized statistic error,
  contains the held-domain intensity without changing its d1--5 bounds,
  preserves labels, and retains ≥70% support at every clip/scale.
- Failure: do not train SCR-DRO; the uncertainty model is not defensible.
- Target: method figure plus environment-statistics table.
- Priority: MUST-RUN.

### B2 — One-Clip Mechanism Isolation

- Claim tested: candidate-order loss adds value beyond identical augmentation.
- Dataset: one SceneFlow train clip; disjoint nuisance trajectories for
  evaluation.
- Systems: augmentation-only adapter; sampled SCR-DRO adapter.
- Metrics: worst-environment candidate misorder, candidate loss, final EPE,
  Bad2, feature norm, singular values of \(I+BA\).
- Setup: rank 8, 2,048 params; \(K=3\); same initialization, environments,
  hardest-clip rule, sequence losses, optimizer, and steps; only
  \(\lambda_{\rm SCR}\) differs.
- Success: SCR-DRO improves held candidate misorder and end-to-end EPE; both
  factors receive gradients in the expected order.
- Failure: reject SCR-DRO immediately; do not widen or tune it.
- Target: pilot table; later appendix sanity.
- Priority: MUST-RUN.

### B3 — Internal Confirmation and Novelty Isolation

- Claim tested: the mechanism survives multiple clips and depends on surface
  coupling.
- Dataset: SceneFlow stage then SCARED d1--5 training; existing d3k3/d4k3/d5k1
  development; d6--7 confirmation only after recipe freeze.
- Systems: equal-parameter adapter FT; augmentation-only; SCR-DRO; SCR-DRO with
  shuffled transport.
- Metrics: EPE primary; Bad2 and natural-discrepancy-stratified EPE secondary;
  DTCE non-regression; candidate misorder.
- Setup: two seeds, one fixed rank and schedule, long training; no test opening.
- Success: ≥3% relative EPE over augmentation-only, improved Bad2, easy-clip
  degradation <0.5%, and most incremental gain removed by shuffled transport.
- Failure: the paper claim collapses to augmentation or is rejected.
- Target: core ablation table.
- Priority: MUST-RUN conditional on B2.

### B4 — Locked Main Result

- Claim tested: one deployable model improves endoscopic stereo video.
- Dataset: train SCARED d1--7; one-shot d8k4/d9k4 and unused DRENDS Seq03--14.
- Systems: released SAV; equal-step full-core FT; equal-parameter adapter FT;
  augmentation-only; SCR-DRO; current single-model fallback.
- Metrics: EPE/Bad2 primary; depth MAE/AbsRel and DTCE/motion-compensated
  consistency secondary; parameters/runtime/memory.
- Setup: all choices frozen; per-clip results; hierarchical paired bootstrap;
  seeds are not counted as independent scenes.
- Success: beat ordinary FT and current single-model fallback spatially without
  temporal regression; same direction on DRENDS.
- Failure: no broad cross-domain or doctoral-level claim.
- Target: main result table and qualitative video.
- Priority: MUST-RUN conditional on B3.

## Run Order and Milestones

| Milestone | Goal | Runs | Decision gate | Cost | Risk |
|---|---|---:|---|---:|---|
| M0 | interface sanity | R001--R003 | all tests/identity/sign pass | completed | none |
| M1 | environment validity | R010--R014 | full coupling best, ≥70% support | 2--4 GPU-h | analytic family may miss real statistics |
| M2 | one-clip isolation | R020--R021 | candidate and final EPE both improve | <3 GPU-h | auxiliary evidence may not control recurrence |
| M3 | two-seed confirmation | R030--R037 | ≥3% EPE, Bad2+, shuffled falsifier | 20--40 GPU-h | ordinary augmentation may explain gain |
| M4 | long locked result | R040--R045 | spatial lead, no temporal regression, DRENDS+ | 60--120 GPU-h | transfer may fail |
| M5 | figures/statistics | conditional | claims only, no rescue runs | 10--20 GPU-h | small independent test cohort |

## Compute and Data Budget

- Conditional total: 92--187 A100 GPU-hours.
- M1/M2 are required before spending M3/M4 compute.
- No annotation or human evaluation required.
- Biggest bottleneck: surface-coupled forward transport and valid-mask
  correctness, not GPU availability.

## Risks and Mitigations

- Environment family misses SCARED: stop at B1; do not train.
- Candidate loss improves rank but not EPE: stop at B2; reject interface.
- Feature norm inflation: report norms/singular values; no normalization rescue.
- Repeatedly inspected d8/d9: keep d8k4/d9k4 and unused DRENDS closed until M4.
- Small test cohort: report per-clip effects and avoid seed-based pseudo
  significance.

## Final Checklist

- [x] Main paper claims frozen
- [x] Novelty isolated by matched augmentation and shuffled transport
- [x] Simplicity defended by one 2,048-parameter interface
- [x] No decorative frontier component
- [x] Nice-to-have runs separated from must-run
- [x] B1 environment gate passed for the strength orbit; single-strength
  point estimate rejected
- [ ] B2 mechanism gate passed
- [ ] B3 confirmation passed
- [ ] B4 locked result passed
