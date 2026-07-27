# Round 1 — Independent Review

Reviewer configuration: GPT-5.6-terra, high reasoning. This replaced an
unresponsive GPT-5.6-sol xhigh review attempt. The requested GPT-5.4 reviewer
was unavailable in the current environment.

## 1. Score

7/10.

## 2. Verdict

**NOT READY**.

## 3. Strongest contribution

The credible core is no longer “keep several disparities,” but: from one frozen
SAV feature/correlation source, retain the SAV disparity as an explicit anchor
and infer a bounded posterior over joint local-motion/disparity paths,
marginalizing spatial-motion alternatives before selecting depth.

The new oracle evidence establishes real headroom. Anchored top-8 candidates
reduce EPE from 0.239 to 0.194 on d3k3, 2.567 to 1.076 on d4k3, and 3.258 to
1.367 on d5k1. This supports a selection/transport bottleneck rather than
merely needing more stereo capacity.

## 4. Fatal weaknesses

1. Oracle candidate quality is not an implementable result. It is
   ground-truth-conditioned and gives no evidence that a learned posterior can
   identify the correct candidate/path, especially after motion uncertainty is
   introduced.
2. “Marginalize local spatial motion” risks becoming an underspecified learned
   optical-flow/warping module. Unless motion states, priors, and compute are
   tightly fixed, the claimed inference mechanism is unfalsifiable.
3. The d4/d5 oracle jumps may expose protocol leakage, anchoring to future or
   reference frames, a changing valid-pixel set, or selection across candidates
   unavailable at the same instant. Audit this before building the paper around
   it.
4. A posterior mean over separated disparity modes can yield physically invalid
   in-between depth. MAP/credible-set reporting must be primary.
5. A causal claim conflicts with any future-frame information inside the SAV
   video backbone. Exact information availability must be stated.

## 5. Novelty collisions

- **BiDAStereo:** triple-frame aligned cost volumes and global motion
  propagation already accumulate temporal stereo evidence. Novelty requires
  preserving joint multimodal correspondence histories and summing over local
  motion alternatives, not another alignment/propagation block.
- **Parameterized Cost Volume:** a multimodal or multi-Gaussian per-frame
  disparity posterior is not new. Novelty must be temporal path inference over
  candidate identity and local motion.
- Generic HMM/CRF/Viterbi cost aggregation is an obvious objection. Sum-product
  alone is not a contribution; frozen-SAV anchored candidate construction and
  path-versus-single-warp evidence must carry the claim.

## 6. Required revisions

1. Define the exact joint state, local-motion support, proposal source,
   information visibility, and marginalization recursion. Keep one trainable
   scorer; the SAV anchor must be non-prunable.
2. Audit oracle recall on identical pixels and frames, report Bad2 and
   per-horizon recall, and exclude candidate/valid-mask leakage.
3. Compare one fixed warp against local-motion marginalization with matched
   candidates, parameters, and runtime.
4. Narrow the paper to one claim. Move calibration, blockwise memory,
   adapted-backbone variants, and forward-backward inference out of the core.
5. Pre-register rejection if learned inference cannot realize a substantial
   fraction of oracle headroom.

## 7. Decisive experiments

1. Reproduce candidate headroom on matched frames/pixels. Stop if it collapses
   under the audit.
2. Compare anchor, per-frame mixture, one-warp histories, and local-motion
   marginalization. Require at least 3% relative EPE over one-warp, at least 5%
   over frozen SAV, and loss of most incremental gain under wrong/shuffled
   temporal edges.
3. Freeze on SCARED d1--7, then transfer to d8--9 and DRENDS. Require the same
   improvement direction, no temporal regression, and larger gains in
   predeclared hard strata.

## 8. Revised one-sentence thesis

With frozen Stereo Any Video features, APCT keeps the SAV disparity anchor
inside a bounded joint posterior over disparity candidates and local
spatial-motion paths, marginalizing motion uncertainty across time to avoid
premature correspondence collapse in radiometrically corrupted endoscopic
stereo video.
