# Refinement Report

**Date**: 2026-07-27
**Rounds**: 4 / 5
**Final Score**: 9.1 / 10
**Final Verdict**: READY for falsification pilot

## Output Files

- Final proposal: `refine-logs/radiance-orbit/FINAL_PROPOSAL.md`
- Review summary: `refine-logs/radiance-orbit/REVIEW_SUMMARY.md`
- Score history: `refine-logs/radiance-orbit/score-history.md`
- Verified interface: `refine-logs/radiance-orbit/INTERFACE_GATE.md`

## Method Evolution

1. Rejected a false 17-bin interpretation of AAPC and retained only nine exact
   center-pixel candidates.
2. Replaced unsupported equality/invariance language with correct-candidate
   ordering under a finite sampled environment set.
3. Replaced generic image-plane corruption with surface-coupled, view-asymmetric
   radiance environments.
4. Aligned the empirical-DRO equation, common mask, worst-clip selection, and
   recurrent implementation exactly.
5. Reduced inference adaptation to one verified 2,048-parameter linear map.

## Pushback and Corrections

- The reviewer initially stated 192 matching channels; local implementation
  proves 32 VDA + 96 fnet = 128, and the reviewer corrected its assessment.
- “Orbit,” “tangent derivative,” “physical renderer,” “logits,” and “scale-free”
  were removed because the implemented objects did not justify them.
- Venue readiness remains below 7 solely because Gate B--D results do not yet
  exist.

## Remaining Weakness

The surface-coupled uncertainty model may not reproduce the radiance directions
that matter after strong ordinary SCARED fine-tuning. The method is rejected if
it does not beat identical augmentation-only training in the one-clip gate.
