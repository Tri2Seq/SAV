# Review Summary

**Problem**: accurate, temporally stable endoscopic stereo video depth beyond
ordinary fine-tuning
**Date**: 2026-07-27
**Rounds**: 4 / 5
**Final Score**: 9.1 / 10
**Final Verdict**: READY for falsification pilot

## Problem Anchor

Estimate accurate and temporally stable metric depth from stereo endoscopic
video. Use SCARED datasets 1--7 for training and datasets 8--9 for testing
following the EndoDAV split, with DRENDS as the secondary transfer benchmark.
Start from the released Stereo Any Video checkpoint and preserve its natural
video prior. The required advance is a mechanism that beats both released SAV
and equal-budget long SCARED fine-tuning; it may not rely on a test-time teacher,
checkpoint ensemble, oracle gauge, or output filter.

## Round-by-Round Resolution

| Round | Main concern | Resolution | Score |
|---|---|---|---:|
| 1 | false 17-candidate interface; unsupported margin equality; augmentation/KD pseudo-novelty | exact center-left nine candidates; worst-ordering objective; surface coupling | 5.2 |
| 2 | wrong candidate sign; finite sampling overstated as continuous DRO; masks/selection unclear | \(b^\star=+\epsilon\); finite ambiguity set; common mask and exact two-pass selection | 7.4 |
| 3 | per-pixel adversary did not match clip-level re-encoding | max of environment mean losses; exact empirical-DRO identity | 7.9 |
| 4 | no method blocker | proposal and 2,048-parameter interface ready for Gate A/B | 9.1 |

## Final Status

- Anchor: preserved; no drift.
- Focus: one mechanism.
- Modernity: uses the released video foundation model as a frozen prior without
  adding a decorative generator or teacher.
- Strongest parts: exact AAPC geometry, fair augmentation control, finite risk
  interpretation, locked failure gates.
- Remaining weakness: there is no positive mechanism evidence yet. READY means
  ready to run the pilot, not paper or thesis readiness.
