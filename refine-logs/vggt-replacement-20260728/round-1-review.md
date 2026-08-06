# Round 0 Reviewer Decision

**Verdict: REFINE, 7.0/10. Implementation is not yet authorized.**

The full VGGT route is independent enough from causal StreamVGGT to justify one
cheap frozen screen, but not enough to skip that screen. The selected DPT hook
is fair. The blocking issue is that the scorer does not yet define one physical
coordinate system and therefore cannot produce a unique, fair result.

## Required Corrections

1. Freeze the deployment path as
   `original uint8 -> official PIL crop preprocessing -> native VGGT latent ->
   bilinear resize to 256x320 canonical grid -> archived GT/mask/offset scorer`,
   with `align_corners=False`, a preprocessing tolerance, and one common-valid
   pixel set.
2. Recompute VDA with the corrected scorer. Sample the raw right feature first,
   then L2-normalize the sampled vector; normalize the left vector likewise and
   freeze epsilon.
3. Define pairwise accuracy as the mean of six separate comparisons between the
   positive and each negative candidate, with ties worth 0.5. The former
   hard-negative definition duplicated top-1.
4. Keep margin only as a diagnostic paired delta. Remove the absolute positive
   margin advancement condition.
5. Singleton and T=5 are sufficient. Report per-window values, but do not add a
   T sweep.
6. A failed corrected gate closes only the fixed-checkpoint, official-preprocess,
   current-tap, separate-view, no-projector direct transplant. It prohibits SAV
   training for that branch, not every possible future VGGT method.

After these manifest-only corrections, prelaunch plus the frozen screen may be
authorized. No new control or larger dataset is required.

