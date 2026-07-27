# Round 5 — Final Independent Review

## Score and verdict

8/10 — **NOT READY**.

## Strongest contribution

The proposal is coherent and falsifiable. Retaining the negative parameter-free
pilot makes the precise hypothesis clear: learned loop evidence plus recursive
multi-path state must beat equally learned per-frame, one-step cycle, and
descriptor-propagation controls. The K+1 recurrence correctly routes invalid or
uninformative right edges through a birth prior.

## Remaining fatal weaknesses

1. Selective-risk labels, margins, calibration, and data separation must be
   specified exactly.
2. PathEvidenceNet contains a descriptor, emission output, and null output; it
   must be one shared trunk/objective rather than several independently tuned
   learned mechanisms.
3. Null resets to the full birth distribution, not automatically to the anchor,
   so birth mass and fallback safety require direct evidence.
4. Until recursion decisively beats the one-step and BiDA-style controls, this
   is a promising inference paper/chapter rather than an excellent PhD thesis.

## Required execution constraints

- Lock a three-way d1--7 development protocol.
- Define the exact supervised selection target using training GT only.
- Fix and report birth mass, null rate, birth-to-anchor/alternative rate,
  fallback rate, and conditional error.
- Train every learned control independently but with identical architecture,
  data, and objective.
- Include Lai-style single-map cycle and BiDAStereo comparisons.

## Final thesis sentence

On frozen SAV features, a single shared PathEvidenceNet can selectively use or
null out uncertain stereo-temporal loop evidence in a bounded posterior over
anchored disparity paths, and its recursive history is useful only if it
outperforms matched one-step cycle and BiDA-style propagation.
