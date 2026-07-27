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
