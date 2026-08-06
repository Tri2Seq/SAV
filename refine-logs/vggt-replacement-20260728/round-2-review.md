# Round 1 Reviewer Decision

**Verdict: REFINE, 8.65/10. Implementation is not yet authorized.**

The hook, canonical attachment, strict cosine, six-negative pairwise metric,
common-valid principle, and branch-specific stopping rule are now sound. Three
remaining ambiguities can still produce multiple nominally compliant results:

1. Scored preprocessing must be unique. The frozen screen must always use the
   exact official PIL path; a tensor analog may be diagnostic only.
2. Freeze the GT/mask transformations, candidate sign, seven-candidate in-bounds
   condition, and require both sequence-level improvements to be strictly
   positive for gate 3.
3. Freeze `eval`, parameter freezing, inference mode, A100 autocast dtype, and
   pre-metric hashing of the script, configuration, and artifacts.

These are manifest-only corrections. No added model, control, T sweep, dataset,
or training is authorized.

